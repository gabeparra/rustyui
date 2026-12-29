//! SDXL VAE, final upsample and full-resolution residuals. cuDNN's
//! default planar BF16 plan can need both input and output reorders as
//! workspace. Write channels together during expansion or normalization,
//! and apply the bias while restoring the planar layout.
use super::{Conv2d, GroupNorm, Res};
use crate::kernels::{self, After};
use anyhow::{Context, Result};
use candle_core::{DType, Tensor};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    #[default]
    Standard,
    ChannelsLast,
    Verify,
}

impl Policy {
    pub(super) fn new(dev: &candle_core::Device, enabled: bool, verify: bool) -> Self {
        if !(enabled || verify) || !kernels::tuned_device(dev) {
            Self::Standard
        } else if verify {
            Self::Verify
        } else {
            Self::ChannelsLast
        }
    }

    pub(super) fn residual(self, layer: &Res, x: &Tensor, path: Pass) -> Result<Tensor> {
        let nhwc = matches!(path, Pass::Encode { nhwc: true });
        if self == Self::Standard || !path.supports(layer.shortcut.is_some()) || !layer.can_reorder(x)? {
            return layer.forward_cl(x, nhwc);
        }
        let control = if self == Self::Verify { Some(layer.forward_cl(x, nhwc)?) } else { None };
        let y = layer.reordered(x)?;
        if let Some(ordinary) = control {
            let label = match path {
                Pass::Decode => "residual",
                Pass::Encode { .. } => "encoder residual",
            };
            anyhow::ensure!(kernels::same_bits(&ordinary, &y)?, "VAE {label} mismatch");
            eprintln!("[engine] checked VAE {label} {}", y.elem_count());
        }
        if matches!(path, Pass::Encode { .. }) {
            static ACTIVE: std::sync::Once = std::sync::Once::new();
            ACTIVE.call_once(|| eprintln!("[engine] selected BF16 VAE encoder layout"));
        }
        Ok(y)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Pass {
    Encode { nhwc: bool },
    Decode,
}

impl Pass {
    // Encoder inputs may use a channels-last projection shortcut in
    // ComfyUI. Only switch the layout of blocks with an identity skip.
    fn supports(self, projection: bool) -> bool {
        !projection || matches!(self, Self::Decode)
    }
}

fn shape(h: usize, w: usize) -> bool {
    matches!((h, w), (1216, 832) | (1024, 1024) | (1536, 1536))
}

fn conv(c: &Conv2d, input: usize, output: usize) -> bool {
    c.padding == 1
        && c.stride == 1
        && c.w.dims() == [output, input, 3, 3]
        && c.w.dtype() == DType::BF16
        && c.b.as_ref().is_some_and(|x| x.dims() == [output] && x.dtype() == DType::BF16 && x.is_contiguous())
}

fn convolve(tokens: Tensor, h: usize, w: usize, c: &Conv2d) -> Result<Tensor> {
    let input = tokens.reshape((1, h, w, c.w.dim(1)?))?.permute((0, 3, 1, 2))?;
    // The two permutes are views. The actual input and output of the
    // convolution stay in channels-last memory. Only the filter needs a separate transpose.
    let y = kernels::cudnn_conv_nhwc(&input, &c.w, &[1; 2], &[1; 2], &[1; 2])?;
    Ok(y.permute((0, 2, 3, 1))?.reshape((1, h * w, c.w.dim(0)?))?)
}

fn norm(x: &Tensor, g: &GroupNorm) -> Result<Tensor> {
    kernels::norm_to_tokens(x, &g.w, &g.b, g.groups, g.eps, true)?.context("unsupported VAE normalization")
}

fn finish(y: Tensor, h: usize, w: usize, c: &Conv2d, op: After<'_>) -> Result<Tensor> {
    kernels::nhwc_to_planes(&y, h, w, c.b.as_ref().context("missing VAE bias")?, &op)?.context("unsupported VAE convolution output")
}

pub(super) fn can_expand(x: &Tensor, c: &Conv2d) -> Result<bool> {
    let (b, ci, h, w) = x.dims4()?;
    Ok(b == 1
        && ci == 256
        && shape(h * 2, w * 2)
        && conv(c, 256, 256)
        && x.is_contiguous()
        && x.dtype() == DType::BF16
        && x.device().is_cuda())
}

pub(super) fn expand(x: &Tensor, c: &Conv2d) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let y = convolve(kernels::expand_tokens(x)?, 2 * h, 2 * w, c)?;
    finish(y, 2 * h, 2 * w, c, After::Bias)
}

impl Res {
    fn can_reorder(&self, x: &Tensor) -> Result<bool> {
        let (b, ci, h, w) = x.dims4()?;
        let projection = match (&self.shortcut, ci) {
            (Some(c), 256) => {
                c.stride == 1
                    && c.padding == 0
                    && c.w.dims() == [128, 256, 1, 1]
                    && c.w.dtype() == DType::BF16
                    && c.b.as_ref().is_none_or(|b| b.dims() == [128] && b.dtype() == DType::BF16 && b.is_contiguous())
            }
            (None, 128) => true,
            _ => false,
        };
        Ok(b == 1
            && shape(h, w)
            && projection
            && conv(&self.conv1, ci, 128)
            && conv(&self.conv2, 128, 128)
            && x.is_contiguous()
            && x.layout().start_offset().is_multiple_of(4)
            && x.dtype() == DType::BF16
            && x.device().is_cuda()
            && [(&self.norm1, ci), (&self.norm2, 128)].into_iter().all(|(n, c)| {
                n.groups == 32
                    && n.w.dims() == [c]
                    && n.b.dims() == [c]
                    && [&n.w, &n.b].into_iter().all(|v| v.dtype() == DType::BF16 && v.is_contiguous())
            }))
    }

    fn reordered(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        let y = convolve(norm(x, &self.norm1)?, h, w, &self.conv1)?;
        let a = finish(y, h, w, &self.conv1, After::Bias)?;
        let tokens = norm(&a, &self.norm2)?;
        drop(a);
        let y = convolve(tokens, h, w, &self.conv2)?;
        let (skip, bias) = match &self.shortcut {
            Some(c) => (c.without_bias(x)?, c.b.as_ref()),
            None => (x.clone(), None),
        };
        finish(y, h, w, &self.conv2, After::Skip(&skip, bias))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoder_limits_layout_changes_to_identity_skips() {
        for nhwc in [true, false] {
            let path = Pass::Encode { nhwc };
            assert!(path.supports(false));
            assert!(!path.supports(true));
        }
        assert!(Pass::Decode.supports(true));
        assert_eq!(Policy::new(&candle_core::Device::Cpu, true, true), Policy::Standard);
    }

    #[test]
    fn limit_vae_to_measured_shapes() {
        for (h, w) in [(1216, 832), (1024, 1024), (1536, 1536)] {
            assert!(shape(h, w))
        }
        for (h, w) in [(832, 1216), (768, 768), (1024, 1536), (0, 0)] {
            assert!(!shape(h, w))
        }
    }

    #[test]
    fn different_channels_and_missing_bias_are_ineligible() -> Result<()> {
        let dev = &candle_core::Device::Cpu;
        let mut c = Conv2d { w: Tensor::zeros((128, 128, 3, 3), DType::BF16, dev)?, b: None, stride: 1, padding: 1 };
        assert!(!conv(&c, 128, 128));
        c.b = Some(Tensor::zeros(128, DType::BF16, dev)?);
        assert!(conv(&c, 128, 128));
        assert!(!conv(&c, 256, 128));
        c.stride = 2;
        assert!(!conv(&c, 128, 128));
        Ok(())
    }
    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_decoder_reorders_check_raw_half_bits() -> Result<()> {
        use candle_core::Device;
        use half::bf16;
        let d = Device::new_cuda(0)?;
        if !kernels::tuned_device(&d) {
            return Ok(());
        }
        let mut s = 29u32;
        let mut noise = |dims: &[usize], amp: f32| -> Result<Tensor> {
            let a = (0..dims.iter().product::<usize>())
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf16::from_f32((s as i32 as f32 / i32::MAX as f32) * amp)
                })
                .collect::<Vec<_>>();
            Ok(Tensor::from_vec(a, dims, &d)?)
        };
        let mut checks = 0;
        for size in [0.125, 2.25] {
            let (h, w) = (80, 96);
            let x = noise(&[1, 256, h / 2, w / 2], size)?;
            let square = Conv2d { w: noise(&[256, 256, 3, 3], 0.04)?, b: Some(noise(&[256], 0.1)?), stride: 1, padding: 1 };
            assert!(!can_expand(&x, &square)?);
            let wide = kernels::upsample2x(&x)?;
            let t = kernels::expand_tokens(&x)?;
            let answer = wide.permute((0, 2, 3, 1))?.contiguous()?.reshape(t.shape())?;
            assert!(kernels::same_bits(&answer, &t)?);
            let y = noise(&[1, h * w, 128], size)?;
            let b = noise(&[128], 0.2)?;
            let u = noise(&[1, 128, h, w], size)?;
            let skip_bias = noise(&[128], 0.13)?;
            let bias = kernels::nhwc_to_planes(&y, h, w, &b, &After::Bias)?.unwrap();
            let planar = y.reshape((1, h, w, 128))?.permute((0, 3, 1, 2))?.contiguous()?;
            let reference = kernels::add_planes(&planar, &b.reshape((1, 128, 1, 1))?, None)?;
            assert!(kernels::same_bits(&bias, &reference)?);
            let g = GroupNorm { w: noise(&[128], 0.9)?, b: noise(&[128], 0.5)?, groups: 32, eps: 1e-6 };
            let ft = norm(&planar, &g)?;
            let expected = g.forward_silu(&planar)?.permute((0, 2, 3, 1))?.contiguous()?.reshape(ft.shape())?;
            assert!(kernels::same_bits(&ft, &expected)?);
            for sb in [None, Some(&skip_bias)] {
                let actual = kernels::nhwc_to_planes(&y, h, w, &b, &After::Skip(&u, sb))?.unwrap();
                let reference = kernels::residual_planes(&u, sb, &planar, Some(&b))?;
                assert!(kernels::same_bits(&actual, &reference)?);
                checks += 1;
            }
        }
        assert_eq!(checks, 4);
        println!("SDXL BF16 decoder checks: {checks}");
        Ok(())
    }
}
