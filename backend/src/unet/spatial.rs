//! Optional layout for the SDXL UNet's stride-one 3×3 convolutions.
//!
//! Arrange filters alongside the other model weights. Allocating persistent
//! filters during the first pass can strand activation memory in the CUDA
//! pool until the UNet is parked. Once used, their addresses stay stable.
use super::{conv, nearest_to, Conv2d, DType, GroupNorm, Result, Source, Tensor};
use crate::kernels::{self, After};
use crate::model::ShapeChecks;
use std::cell::{Cell, RefCell};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    // Channels last, with the first usage still to be decided.
    Prepared,
    Planes,
    ChannelsLast,
}

pub(crate) struct SpatialConv {
    weight: RefCell<Tensor>,
    pub(super) bias: Option<Tensor>,
    layout: Cell<Layout>,
    checked: Option<ShapeChecks>,
}

impl SpatialConv {
    pub(super) fn load(s: &Source, name: &str) -> Result<Self> {
        let layer = conv(s, name, 1)?;
        let choice = if s.patching.tuned_unet && !s.patching.classic && s.dev.is_cuda() && layer.w.dtype() == DType::F16 {
            Some(s.patching.shape_checks(name))
        } else {
            None
        };
        Self::new(layer, choice)
    }

    pub(super) fn candidate(&self) -> bool {
        self.layout.get() != Layout::Planes
    }

    fn new(layer: Conv2d, choice: Option<ShapeChecks>) -> Result<Self> {
        let w = layer.w;
        let eligible = choice.is_some()
            && layer.stride == 1
            && layer.padding == 1
            && layer.b.is_some()
            && w.dtype() == DType::F16
            && w.device().is_cuda()
            && w.is_contiguous()
            && matches!(w.dims(),[_,ci,3,3] if *ci!=0 && ci.is_multiple_of(32));
        let (weight, layout) = if eligible {
            let (co, ci, _, _) = w.dims4()?;
            let packed = kernels::planes_to_tokens(&w)?.reshape((co, 3, 3, ci))?;
            (packed, Layout::Prepared)
        } else {
            (w, Layout::Planes)
        };
        Ok(Self { weight: RefCell::new(weight), bias: layer.b, layout: Cell::new(layout), checked: choice })
    }

    fn capturing(w: &Tensor) -> Result<bool> {
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let candle_core::Device::Cuda(dev) = w.device() else { return Ok(false) };
        Ok(dev.cuda_stream().capture_status()? != CU_STREAM_CAPTURE_STATUS_NONE)
    }

    // Padding for these layers is always one for 3x3. Keep other filter
    // widths intact on the ordinary path as well.
    fn reference(&self) -> Result<Conv2d> {
        let w = self.weight.borrow();
        let w = if self.candidate() {
            let (out, h, k, channels) = w.dims4()?;
            kernels::tokens_to_planes(&w.reshape((out, h * k, channels))?, h, k, None)?
        } else {
            w.clone()
        };
        Ok(Conv2d { padding: w.dim(2)? / 2, w, b: self.bias.clone(), stride: 1 })
    }

    pub(super) fn planes(&self) -> Result<Conv2d> {
        let layer = self.reference()?;
        if self.layout.get() == Layout::Prepared {
            // Keep a planar filter permanently on a first-use fallback.
            // In a capture even the conversion reads the packed address,
            // so that address must remain valid for subsequent replays.
            if Self::capturing(&layer.w)? {
                self.layout.set(Layout::ChannelsLast);
            } else {
                *self.weight.borrow_mut() = layer.w.clone();
                self.layout.set(Layout::Planes);
            }
        }
        Ok(layer)
    }

    /// The two input transforms are group normalization plus SiLU and
    /// exact 2x nearest-neighbor expansion. Both write channels last.
    pub(super) fn fused(&self, x: &Tensor, norm: Option<&GroupNorm>, after: After<'_>) -> Result<Option<Tensor>> {
        if self.layout.get() == Layout::Planes || x.dtype() != DType::F16 || !x.is_contiguous() {
            return Ok(None);
        }
        let (Some(bias), Some(choices)) = (&self.bias, &self.checked) else { return Ok(None) };
        let (n, c, h, w) = x.dims4()?;
        let up = norm.is_none();
        let (oh, ow) = if up { (h.saturating_mul(2), w.saturating_mul(2)) } else { (h, w) };
        let shape = (n, h, w);
        let known = choices.borrow().get(&shape).copied();
        if known == Some(false)
            || (known.is_none() && choices.borrow().len() >= 8)
            || !c.is_multiple_of(32)
            || c == 0
            || n == 0
            || n.saturating_mul(c) > 65535
            || oh.saturating_mul(ow) > i32::MAX as usize
            || h * w == 0
            || !(oh * ow).is_multiple_of(4)
        {
            return Ok(None);
        }
        // A new size must be checked outside graph capture.
        if known.is_none() && Self::capturing(x)? {
            return Ok(None);
        }
        let reference = if known.is_none() {
            let input = if let Some(g) = norm { g.forward_silu(x)? } else { nearest_to(x, oh, ow)? };
            Some(self.reference()?.without_bias(&input)?)
        } else {
            None
        };
        let t = if let Some(g) = norm {
            let Some(t) = kernels::group_norm_tokens(x, &g.w, &g.b, g.groups, g.eps, true)? else { return Ok(None) };
            t
        } else {
            kernels::expand_tokens(x)?
        };
        let raw = kernels::unet_convolution(&t, oh, ow, &self.weight.borrow(), up)?;
        drop(t);
        let Some(y) = raw else {
            choices.borrow_mut().insert(shape, false);
            return Ok(None);
        };
        if let Some(usual) = reference {
            let exact = kernels::same_bits(&kernels::tokens_to_planes(&y, oh, ow, None)?, &usual)?;
            choices.borrow_mut().insert(shape, exact);
            if !exact {
                return Ok(None);
            }
            if crate::profile::enabled() {
                eprintln!("[engine] SDXL layout {:?} to {} channels", shape, y.dim(2)?);
            }
        }
        self.layout.set(Layout::ChannelsLast);
        Ok(kernels::nhwc_to_planes(&y, oh, ow, bias, &after)?)
    }

    pub(super) fn upsample(&self, x: &Tensor, height: usize, width: usize) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        if (height, width) == (2 * h, 2 * w) {
            if let Some(y) = self.fused(x, None, After::Bias)? {
                return Ok(y);
            }
        }
        Ok(self.planes()?.forward(&nearest_to(x, height, width)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn unsupported_filter_keeps_the_original_layout() -> Result<()> {
        let w = Tensor::ones((2, 3, 1, 1), DType::F32, &Device::Cpu)?;
        let c = SpatialConv::new(Conv2d { w: w.clone(), b: None, padding: 0, stride: 1 }, Some(ShapeChecks::default()))?;
        assert!(!c.candidate());
        assert_eq!(c.planes()?.w.id(), w.id());
        Ok(())
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_spatial_conv_matches_bias_embedding_skip_and_odd_sizes() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let mut seed = 333u32;
        let mut noise = |shape: &[usize], scale: f32| -> Result<Tensor> {
            let data: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    half::f16::from_f32(seed as i32 as f32 / i32::MAX as f32 * scale)
                })
                .collect();
            Ok(Tensor::from_vec(data, shape, &dev)?)
        };
        let mut used = 0;
        for (c, h, w) in [(320, 128, 128), (640, 76, 52), (1280, 38, 26)] {
            let g = GroupNorm { w: noise(&[c], 1.3)?, b: noise(&[c], 0.2)?, groups: 32, eps: 1e-5 };
            let conv = Conv2d { w: noise(&[c, c, 3, 3], 0.02)?, b: Some(noise(&[c], 0.4)?), stride: 1, padding: 1 };
            let layer =
                || SpatialConv::new(Conv2d { w: conv.w.clone(), b: conv.b.clone(), stride: 1, padding: 1 }, Some(ShapeChecks::default()));
            let normal = layer()?;
            let up = layer()?;
            let fallback = layer()?;
            assert_eq!(fallback.layout.get(), Layout::Prepared);
            assert!(kernels::same_bits(&fallback.reference()?.w, &conv.w)?);
            let planar = fallback.planes()?;
            assert!(kernels::same_bits(&planar.w, &conv.w)?);
            assert_eq!(fallback.layout.get(), Layout::Planes);
            assert_eq!(fallback.planes()?.w.id(), planar.w.id());
            let original = normal.weight.borrow().id();
            for (height, width) in [(h, w), (h, w), (64, 64)] {
                let x = noise(&[2, c, height, width], 2.0)?;
                let e = noise(&[2, c, 1, 1], 0.8)?;
                let skip_bias = noise(&[c], 0.1)?;
                let input = g.forward_silu(&x)?;
                let want = conv.forward_plus(&input, &e)?;
                let y = match normal.fused(&x, Some(&g), After::Embedding(&e))? {
                    Some(t) => {
                        assert_eq!(normal.weight.borrow().id(), original);
                        assert_eq!(normal.layout.get(), Layout::ChannelsLast);
                        used += 1;
                        t
                    }
                    None => normal.planes()?.forward_plus(&input, &e)?,
                };
                assert!(kernels::same_bits(&want, &y)?);
                let expected = kernels::residual_planes(&x, Some(&skip_bias), &conv.without_bias(&input)?, conv.b.as_ref())?;
                if let Some(t) = normal.fused(&x, Some(&g), After::Skip(&x, Some(&skip_bias)))? {
                    assert!(kernels::same_bits(&expected, &t)?);
                }
                let small = noise(&[2, c, height / 2, width / 2], 0.6)?;
                let want = conv.forward(&nearest_to(&small, height, width)?)?;
                assert!(kernels::same_bits(&want, &up.upsample(&small, height, width)?)?);
            }
            // Fallback on a later size must leave the packed filter alive.
            let address = up.weight.borrow().id();
            let x = noise(&[1, c, 5, 7], 1.0)?;
            let want = conv.forward(&nearest_to(&x, 9, 13)?)?;
            assert!(kernels::same_bits(&want, &up.upsample(&x, 9, 13)?)?);
            assert_eq!(address, up.weight.borrow().id());
            assert!(kernels::same_bits(&conv.w, &normal.planes()?.w)?);
        }
        println!("SDXL checked channels-last results: {used}");
        Ok(())
    }
}
