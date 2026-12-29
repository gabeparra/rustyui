//! ESRGAN (RRDBNet, "old" key layout) as spandrel builds it, run the way ComfyUI's
//! ImageUpscaleWithModel does: f32, 512-pixel tiles overlapping by 32, each clamped to [0, 1] as
//! spandrel's call clamps it, then feathered and averaged. The convolutions run on NCHW memory,
//! which is what torch gets from a VAEDecode picture, or channels-last on cuDNN's NHWC engines
//! when the picture is NHWC memory (LoadImage's): torch keeps that layout through every tile, cat,
//! residual add and upsample, so every convolution of the model runs that way (`nhwc`).

use crate::nn::Conv2d;
use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::Path;

struct Rdb {
    convs: Vec<Conv2d>, // conv1..conv5
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DensePlan {
    Standard,
    Check,
    Tuned,
}

/// One decision per measured geometry and loaded upscaler. Switching the
/// orientation of a partial tile can change the cuDNN plan and its rounding.
struct DensePlans {
    full: Cell<DensePlan>,
    edges: [Cell<DensePlan>; 4],
}

impl DensePlans {
    fn new(initial: DensePlan) -> Self {
        Self { full: Cell::new(initial), edges: std::array::from_fn(|_| Cell::new(initial)) }
    }

    fn select(&self, shape: &[usize]) -> Option<&Cell<DensePlan>> {
        match shape {
            [1, 160, 512, 512] => Some(&self.full),
            [1, 160, 512, 64] => Some(&self.edges[0]),
            [1, 160, 64, 512] => Some(&self.edges[1]),
            [1, 160, 512, 96] => Some(&self.edges[2]),
            [1, 160, 96, 512] => Some(&self.edges[3]),
            _ => None,
        }
    }
}

fn dense_conv(x: &Tensor, c: &Conv2d, plans: &DensePlans) -> candle_core::Result<Tensor> {
    let standard = || crate::kernels::cudnn_conv(x, &c.w, &[c.padding; 2], &[c.stride; 2], &[1; 2]);
    let Some(plan) = plans.select(x.dims()) else { return standard() };
    if plan.get() == DensePlan::Standard || x.dtype() != DType::F32 || c.w.dims() != [32, 160, 3, 3] || c.padding != 1 || c.stride != 1 {
        return standard();
    }
    if plan.get() == DensePlan::Tuned {
        if let Some(y) = crate::kernels::esrgan_dense_conv(x, &c.w)? {
            return Ok(y);
        }
        plan.set(DensePlan::Standard);
        return standard();
    }
    // A retry after an allocation failure must use the ordinary path.
    plan.set(DensePlan::Standard);
    let reference = standard()?;
    let Some(trial) = crate::kernels::esrgan_dense_conv(x, &c.w)? else {
        return Ok(reference);
    };
    if crate::kernels::same_bits(&reference, &trial)? {
        plan.set(DensePlan::Tuned);
    } else {
        eprintln!("[engine] ESRGAN convolution differed, keeping the standard plan");
    }
    Ok(reference)
}

/// one of the model's convolutions, channels-last when `nhwc`
fn run_conv(c: &Conv2d, x: &Tensor, nhwc: bool) -> Result<Tensor> {
    Ok(if nhwc { c.forward_nhwc(x)? } else { c.forward(x)? })
}

/// Diagnostic stage captures also need the pre-activation tensor.
fn activated(c: &Conv2d, x: Tensor, nhwc: bool, capture: Option<&mut dyn FnMut(&Tensor) -> Result<()>>) -> Result<Tensor> {
    if let (false, None, Some(bias), DType::F32, 1) = (nhwc, capture.as_ref(), &c.b, x.dtype(), c.stride) {
        return Ok(crate::profile::time("conv2d + leaky", x.device(), || crate::kernels::esrgan_conv_leaky(&x, &c.w, bias, c.padding))?);
    }
    let y = run_conv(c, &x, nhwc)?;
    drop(x);
    if let Some(stage) = capture {
        stage(&y)?;
    }
    leaky(&y)
}

impl Rdb {
    /// The first channels hold the residual input. Subsequent convolutions
    /// append their activations, then conv5 updates the prefix in place.
    fn update_prefix(&self, buf: &Tensor, width: usize, last: bool, plan: &DensePlans) -> Result<()> {
        use crate::kernels::EsrganStore;
        let capacity = buf.dim(0)?.checked_sub(width).context("missing ESRGAN skip space")?;
        let mut channels = width;
        for (i, c) in self.convs.iter().enumerate() {
            let residual = i == 4;
            let (out, input, _, _) = c.w.dims4()?;
            anyhow::ensure!(input == channels && (!residual || out == width), "unexpected ESRGAN block width");
            let x = buf.narrow(0, 0, input)?.unsqueeze(0)?;
            anyhow::ensure!(input <= capacity, "ESRGAN features overlap the skip");
            let (dst, op) = if !residual {
                anyhow::ensure!(channels + out <= capacity, "ESRGAN output overlaps the skip");
                (buf.narrow(0, channels, out)?, EsrganStore::Append)
            } else if last {
                (buf.clone(), EsrganStore::GroupResidual)
            } else {
                (buf.narrow(0, 0, width)?, EsrganStore::Residual)
            };
            let bias = c.b.as_ref().context("missing ESRGAN bias")?;
            crate::profile::time("conv2d + store", buf.device(), || {
                let y = dense_conv(&x, c, plan)?;
                dst.inplace_op3(&y, bias, &op)
            })?;
            channels += out;
        }
        Ok(())
    }

    /// A tile is a single NCHW picture. The input to each of the first
    /// four convolutions is a prefix of the next input. Append just the
    /// new channels. Every operation uses the same CUDA stream.
    fn forward_into(&self, x: &Tensor, buf: &Tensor) -> Result<Tensor> {
        let mut channels = x.dim(1)?;
        buf.slice_set(&x.squeeze(0)?.contiguous()?, 0, 0)?;
        for (i, c) in self.convs.iter().enumerate() {
            anyhow::ensure!(channels == c.w.dim(1)?, "unexpected ESRGAN block width");
            let input = buf.narrow(0, 0, channels)?.unsqueeze(0)?;
            if i == 4 {
                let y = c.forward(&input)?;
                return Ok((y.affine(0.2, 0.0)? + x)?);
            }
            let y = activated(c, input, false, None)?;
            buf.slice_set(&y.squeeze(0)?.contiguous()?, 0, channels)?;
            channels += y.dim(1)?;
        }
        bail!("RDB without conv5")
    }

    fn forward(&self, x: &Tensor, nhwc: bool) -> Result<Tensor> {
        let mut feats = vec![x.clone()];
        for (i, c) in self.convs.iter().enumerate() {
            let inp = Tensor::cat(&feats, 1)?;
            let y = run_conv(c, &inp, nhwc)?;
            if i < 4 {
                feats.push(leaky(&y)?);
            } else {
                // x5 * 0.2 + x
                return Ok((y.affine(0.2, 0.0)? + x)?);
            }
        }
        bail!("RDB without conv5")
    }
}

fn leaky(x: &Tensor) -> Result<Tensor> {
    // Reuse the existing f32 activation kernel. One less full-size
    // allocation at 64 channels and 2048 by 2048 saves a GiB.
    if x.device().is_cuda() && x.dtype() == DType::F32 && x.is_contiguous() && x.elem_count() <= u32::MAX as usize {
        return Ok(crate::kernels::torch_leaky_relu_f32(x, 0.2)?);
    }
    Ok(x.maximum(&x.affine(0.2, 0.0)?)?)
}

/// Write each planar rectangle using Candle's strided 2-D copy. The source
/// contains the completed sum for this tile. Keep the overlap order identical.
/// Both tensors are private to the single-image, inference-only upscaler.
fn write_tile(dst: &Tensor, tile: &Tensor, y: usize, x: usize) -> Result<()> {
    let (b, c, h, w) = dst.dims4()?;
    let (tb, tc, th, tw) = tile.dims4()?;
    if b != 1 || tb != 1 || tc != c || th > h || tw > w || y > h - th || x > w - tw || !dst.is_contiguous() {
        bail!("upscaler: invalid canvas or tile bounds");
    }
    let canvas = dst.flatten_all()?;
    let pixels = tile.contiguous()?.flatten_all()?;
    for channel in 0..c {
        let rows = canvas.narrow(0, (channel * h + y) * w, th * w)?.reshape((th, w))?;
        let src = pixels.narrow(0, channel * th * tw, th * tw)?.reshape((th, tw))?;
        rows.slice_set(&src, 1, x)?;
    }
    Ok(())
}

/// A final 2x expansion followed by three radius-one convolutions.
/// Four halo rows keep both boundaries on nearest-neighbor pairs.
/// Only disjoint central rows are copied back into each RGB plane.
fn finish_bands(h: &Tensor, up: &Conv2d, hr: &Conv2d, last: &Conv2d) -> Result<Tensor> {
    let (_, _, height, width) = h.dims4()?;
    let (rows, cols) = (2 * height, 2 * width);
    let canvas = Tensor::zeros((1, 3, rows, cols), DType::F32, h.device())?;
    let dst = canvas.flatten_all()?;
    for y in (0..rows).step_by(512) {
        let end = (y + 512).min(rows);
        let lo = y.saturating_sub(4);
        let hi = (end + 4).min(rows);
        let wide = crate::kernels::upsample2x_rows(h, lo / 2, hi / 2)?;
        let first = activated(up, wide, false, None)?;
        let high = activated(hr, first, false, None)?;
        let rgb = run_conv(last, &high, false)?;
        drop(high);
        anyhow::ensure!(rgb.is_contiguous() && rgb.dims() == [1, 3, hi - lo, cols], "unexpected RGB band");
        let flat = rgb.flatten_all()?;
        for channel in 0..3 {
            let start = (channel * (hi - lo) + y - lo) * cols;
            let src = flat.narrow(0, start, (end - y) * cols)?;
            dst.slice_set(&src, 0, (channel * rows + y) * cols)?;
        }
    }
    Ok(canvas)
}

pub struct Esrgan {
    dense_plans: DensePlans,
    tail_plan: Cell<DensePlan>,
    first: Conv2d,
    blocks: Vec<[Rdb; 3]>,
    trunk: Conv2d,
    up: Vec<Conv2d>,
    hr: Conv2d,
    last: Conv2d,
    pub scale: usize,
}

fn conv(sd: &HashMap<String, Tensor>, p: &str, dev: &Device) -> Result<Conv2d> {
    let w = sd.get(&format!("{p}.weight")).with_context(|| format!("upscaler: no {p}.weight"))?.to_device(dev)?.to_dtype(DType::F32)?;
    let b = sd.get(&format!("{p}.bias")).map(|b| b.to_device(dev)?.to_dtype(DType::F32)).transpose()?;
    let k = w.dim(2)?;
    Ok(Conv2d { w, b, stride: 1, padding: k / 2 })
}

impl Esrgan {
    /// A separate set of weights for the final image only. Keep the cached
    /// full-precision model for any upscale followed by a second denoise.
    pub fn half_for_output(&self) -> Result<Self> {
        let cast = |c: &Conv2d| -> Result<Conv2d> {
            Ok(Conv2d {
                w: c.w.to_dtype(DType::F16)?,
                b: c.b.as_ref().map(|b| b.to_dtype(DType::F16)).transpose()?,
                stride: c.stride,
                padding: c.padding,
            })
        };
        let block = |b: &Rdb| -> Result<Rdb> { Ok(Rdb { convs: b.convs.iter().map(cast).collect::<Result<_>>()? }) };
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for [a, b, c] in &self.blocks {
            blocks.push([block(a)?, block(b)?, block(c)?]);
        }
        Ok(Self {
            dense_plans: DensePlans::new(DensePlan::Standard),
            tail_plan: Cell::new(DensePlan::Standard),
            first: cast(&self.first)?,
            blocks,
            trunk: cast(&self.trunk)?,
            up: self.up.iter().map(cast).collect::<Result<_>>()?,
            hr: cast(&self.hr)?,
            last: cast(&self.last)?,
            scale: self.scale,
        })
    }

    pub fn load(path: &Path, dev: &Device, tuned: bool) -> Result<Self> {
        let mut tensors = candle_core::pickle::read_all(path).with_context(|| format!("read {}", path.display()))?;
        if tensors.iter().any(|(k, _)| k.starts_with("params_ema.")) {
            tensors = tensors.into_iter().filter_map(|(k, v)| k.strip_prefix("params_ema.").map(|s| (s.to_string(), v))).collect();
        }
        let sd: HashMap<String, Tensor> = tensors.into_iter().collect();
        if !sd.contains_key("model.1.sub.0.RDB1.conv1.0.weight") {
            bail!("{}: not an old-layout ESRGAN (RRDBNet) file; only that kind is read so far", path.display());
        }
        let mut blocks = vec![];
        let mut i = 0;
        while sd.contains_key(&format!("model.1.sub.{i}.RDB1.conv1.0.weight")) {
            let rdb = |r: usize| -> Result<Rdb> {
                Ok(Rdb { convs: (1..=5).map(|c| conv(&sd, &format!("model.1.sub.{i}.RDB{r}.conv{c}.0"), dev)).collect::<Result<_>>()? })
            };
            blocks.push([rdb(1)?, rdb(2)?, rdb(3)?]);
            i += 1;
        }
        // after the trunk: upconv blocks (model.3, model.6, ...), then HR conv and the last conv
        let mut idx: Vec<usize> = sd
            .keys()
            .filter_map(|k| k.strip_prefix("model.")?.strip_suffix(".weight")?.parse::<usize>().ok())
            .filter(|&n| n >= 2)
            .collect();
        idx.sort();
        anyhow::ensure!(idx.len() >= 3, "upscaler: unexpected layout");
        let (last_i, hr_i) = (idx[idx.len() - 1], idx[idx.len() - 2]);
        let up: Vec<Conv2d> = idx[..idx.len() - 2].iter().map(|n| conv(&sd, &format!("model.{n}"), dev)).collect::<Result<_>>()?;
        let scale = 1 << up.len();
        let plan = if tuned && crate::kernels::tuned_device(dev) { DensePlan::Check } else { DensePlan::Standard };
        Ok(Esrgan {
            dense_plans: DensePlans::new(plan),
            tail_plan: Cell::new(plan),
            first: conv(&sd, "model.0", dev)?,
            trunk: conv(&sd, &format!("model.1.sub.{i}"), dev)?,
            blocks,
            up,
            hr: conv(&sd, &format!("model.{hr_i}"), dev)?,
            last: conv(&sd, &format!("model.{last_i}"), dev)?,
            scale,
        })
    }

    fn forward(&self, x: &Tensor, nhwc: bool) -> Result<Tensor> {
        self.forward_with(x, nhwc, false, &mut |_, _| Ok(()))
    }

    /// The model as spandrel's ImageModelDescriptor calls it: the output clamped to [0, 1], so in
    /// tiled_scale each tile is clamped before the tiles are blended
    fn call(&self, x: &Tensor, nhwc: bool) -> Result<Tensor> {
        // Cast the tile, never the full canvas. Blending stays in f32.
        let tile = x.to_dtype(self.first.w.dtype())?;
        Ok(self.forward(&tile, nhwc)?.to_dtype(DType::F32)?.clamp(0f32, 1f32)?)
    }

    /// The model as spandrel's Sequential runs it, `stage` seeing each top-level module's output
    /// under its index there: 0 the first conv, 1 the trunk with its shortcut, then each upsample,
    /// conv and LeakyReLU, the HR conv and its LeakyReLU, and the last conv.
    fn forward_with(&self, x: &Tensor, nhwc: bool, capture: bool, stage: &mut dyn FnMut(usize, &Tensor) -> Result<()>) -> Result<Tensor> {
        crate::profile::scope("esrgan");
        let fea = run_conv(&self.first, x, nhwc)?;
        stage(0, &fea)?;
        let mut h = fea.clone();
        let (n, _, height, width) = h.dims4()?;
        let reuse = !nhwc && n == 1 && h.device().is_cuda() && !self.blocks.is_empty();
        if reuse {
            let channels = self.blocks[0][0].convs[4].w.dim(1)?;
            let direct = h.dtype() == DType::F32 && self.blocks.iter().flatten().all(|b| b.convs.iter().all(|c| c.b.is_some()));
            if direct {
                // Keep the group input after the growing feature prefix. Only
                // the first group needs initialization from outside this buffer.
                let features = h.dim(1)?;
                let buf = Tensor::zeros((channels + features, height, width), h.dtype(), h.device())?;
                let start = h.squeeze(0)?;
                buf.slice_set(&start, 0, 0)?;
                buf.slice_set(&start, 0, channels)?;
                for [a, b, c] in &self.blocks {
                    a.update_prefix(&buf, features, false, &self.dense_plans)?;
                    b.update_prefix(&buf, features, false, &self.dense_plans)?;
                    c.update_prefix(&buf, features, true, &self.dense_plans)?;
                }
                h = buf.narrow(0, 0, features)?.unsqueeze(0)?;
            } else {
                let buf = Tensor::zeros((channels, height, width), h.dtype(), h.device())?;
                for [a, b, c] in &self.blocks {
                    let o = c.forward_into(&b.forward_into(&a.forward_into(&h, &buf)?, &buf)?, &buf)?;
                    h = (o.affine(0.2, 0.0)? + &h)?;
                }
            }
        } else {
            for [a, b, c] in &self.blocks {
                let o = c.forward(&b.forward(&a.forward(&h, nhwc)?, nhwc)?, nhwc)?;
                h = (o.affine(0.2, 0.0)? + &h)?;
            }
        }
        h = (run_conv(&self.trunk, &h, nhwc)? + &fea)?;
        drop(fea);
        stage(1, &h)?;
        let mut k = 2;
        let mut comparison = None;
        for (index, u) in self.up.iter().enumerate() {
            let last_expansion = index + 1 == self.up.len();
            if last_expansion
                && self.up.len() == 2
                && !capture
                && !nhwc
                && self.dense_plans.full.get() == DensePlan::Tuned
                && self.tail_plan.get() != DensePlan::Standard
                && h.dims() == [1, 64, 1024, 1024]
                && h.is_contiguous()
                && h.dtype() == DType::F32
                && [(u, 64), (&self.hr, 64), (&self.last, 3)].into_iter().all(|(c, out)| {
                    c.stride == 1
                        && c.padding == 1
                        && c.b.as_ref().is_some_and(|b| b.dims() == [out] && b.is_contiguous() && b.dtype() == DType::F32)
                        && c.w.dtype() == DType::F32
                        && c.w.dims() == [out, 64, 3, 3]
                })
            {
                if self.tail_plan.get() == DensePlan::Tuned {
                    return finish_bands(&h, u, &self.hr, &self.last);
                }
                self.tail_plan.set(DensePlan::Standard);
                comparison = Some(finish_bands(&h, u, &self.hr, &self.last)?);
                // The reference path needs two full 1 GiB feature maps.
                // Let the stream retire the band workspaces before allocating
                // those maps. Only the first checked tile pays for this wait.
                h.device().synchronize()?;
            }
            let wide = crate::kernels::upsample2x(&h)?;
            drop(h);
            stage(k, &wide)?;
            let mut save = |y: &Tensor| stage(k + 1, y);
            h = activated(u, wide, nhwc, if capture { Some(&mut save) } else { None })?;
            stage(k + 2, &h)?;
            k += 3;
        }
        let mut save = |y: &Tensor| stage(k, y);
        h = activated(&self.hr, h, nhwc, if capture { Some(&mut save) } else { None })?;
        stage(k + 1, &h)?;
        let out = run_conv(&self.last, &h, nhwc)?;
        if let Some(banded) = comparison {
            drop(h);
            if crate::kernels::same_bits(&out, &banded)? {
                self.tail_plan.set(DensePlan::Tuned);
                eprintln!("[engine] checked full ESRGAN RGB tile against 512-row bands");
            } else {
                eprintln!("[engine] ESRGAN band result differed, keeping full tiles");
            }
        }
        stage(k + 2, &out)?;
        Ok(out)
    }

    /// comfy.utils.tiled_scale with tile 512, overlap 32, then clamp to [0, 1].
    /// image: (1, 3, h, w) f32 in [0, 1]; `nhwc` when ComfyUI holds it as NHWC memory.
    pub fn upscale(&self, image: &Tensor, nhwc: bool) -> Result<Tensor> {
        let compact = !nhwc && self.dense_plans.full.get() != DensePlan::Standard && self.first.w.dtype() == DType::F32;
        Self::tiled(image, self.scale, compact, |tile| self.call(tile, nhwc))
    }

    fn tiled(image: &Tensor, s: usize, compact: bool, mut predict: impl FnMut(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        let (b, c, h, w) = image.dims4()?;
        anyhow::ensure!(b == 1 && c == 3, "upscale: one RGB image at a time");
        let (tile, overlap) = (512usize, 32usize);
        let dev = image.device();
        if h <= tile && w <= tile {
            return predict(image);
        }
        let positions = |n: usize| -> Vec<usize> {
            if n > tile {
                (0..n - overlap).step_by(tile - overlap).collect()
            } else {
                vec![0]
            }
        };
        let (oh, ow) = (h * s, w * s);
        let out = Tensor::zeros((1, 3, oh, ow), DType::F32, dev)?;
        // Both measured grids have at least 64 input pixels in the
        // final tile, so its first and last feathers cannot intersect.
        let direct = compact && s == 4 && dev.is_cuda() && h == w && matches!(h, 1024 | 1536);
        let div = if direct { None } else { Some(Tensor::zeros((1, 1, oh, ow), DType::F32, dev)?) };
        for py in positions(h) {
            for px in positions(w) {
                let y0 = py.min(h.saturating_sub(overlap));
                let x0 = px.min(w.saturating_sub(overlap));
                let th = tile.min(h - y0);
                let tw = tile.min(w - x0);
                let ps = predict(&image.narrow(2, y0, th)?.narrow(3, x0, tw)?)?;
                let Some(div) = div.as_ref() else {
                    let tile = crate::kernels::FeatherTile { top: y0 * s, left: x0 * s };
                    out.inplace_op2(&ps.contiguous()?, &tile)?;
                    continue;
                };
                let (ph, pw) = (th * s, tw * s);
                // feather: ramps of (t+1)/f over the first and last f rows and columns
                let f = overlap * s;
                let ramp = |n: usize| -> Vec<f32> {
                    let mut m = vec![1f32; n];
                    if f < n {
                        for t in 0..f {
                            let a = (t + 1) as f32 / f as f32;
                            m[t] *= a;
                            m[n - 1 - t] *= a;
                        }
                    }
                    m
                };
                let my = Tensor::from_vec(ramp(ph), (1, 1, ph, 1), dev)?;
                let mx = Tensor::from_vec(ramp(pw), (1, 1, 1, pw), dev)?;
                let mask = my.broadcast_mul(&mx)?;
                let (uy, ux) = (y0 * s, x0 * s);
                let ly = ph.min(oh - uy);
                let lx = pw.min(ow - ux);
                let ps = ps.narrow(2, 0, ly)?.narrow(3, 0, lx)?;
                let mask = mask.narrow(2, 0, ly)?.narrow(3, 0, lx)?;
                let add = ps.broadcast_mul(&mask)?;
                let cur = out.narrow(2, uy, ly)?.narrow(3, ux, lx)?;
                write_tile(&out, &(cur + add)?, uy, ux)?;
                let curd = div.narrow(2, uy, ly)?.narrow(3, ux, lx)?;
                write_tile(div, &(curd + mask)?, uy, ux)?;
            }
        }
        match div {
            Some(div) => Ok(out.broadcast_div(&div)?.clamp(0f32, 1f32)?),
            None => Ok(out),
        }
    }
}

/// debug-esrgan MODEL REF (refs/esrgan_ref.py): each tile ImageUpscaleWithModel cuts, the
/// model's output for it against ComfyUI's, then the node's result; in the tiles that hold the
/// pixel the capture names, every stage of the model in its window around that pixel
pub fn debug_esrgan(model: &Path, refs: &Path, dev: &Device) -> Result<()> {
    let up = Esrgan::load(model, dev, false)?;
    let meta = crate::ltx_upsampler::metadata(refs)?;
    let info: serde_json::Value = serde_json::from_str(meta.get("info").and_then(|v| v.as_str()).context("the capture has no info")?)?;
    let r = unsafe { candle_core::safetensors::MmapedSafetensors::new(refs)? };
    let get = |n: &str| -> Result<Tensor> { r.load(n, dev).with_context(|| format!("no {n} in the capture")) };
    let report = |name: &str, ours: &Tensor, theirs: &Tensor| -> Result<()> {
        let ours = ours.to_dtype(DType::F32)?.reshape(theirs.dims())?;
        let d = (&ours - theirs)?.abs()?;
        let differ = d.ne(0f32)?.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()?;
        let max = d.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        println!(
            "{name:44} {differ:>9} of {:>9} differ, max |d| {max:.3e}{}",
            theirs.elem_count(),
            if differ == 0.0 { " exact" } else { "" }
        );
        Ok(())
    };
    // the capture's picture memory (RUSTYUI_ESRGAN_NHWC=1 there): NHWC runs every conv channels-last
    let nhwc = info["image_memory"].as_str() == Some("nhwc");
    println!("pixel {}, torch's cuDNN {}, the picture in {} memory", info["pixel"], info["cudnn"], if nhwc { "NHWC" } else { "NCHW" });
    for (i, tile) in info["tiles"].as_array().context("the capture has no tiles")?.iter().enumerate() {
        let wins = tile["windows"].as_object().cloned().unwrap_or_default();
        let mut seen = vec![];
        let out = up
            .forward_with(&get(&format!("tile{i}.in"))?, nhwc, true, &mut |k, t| {
                if let Some(w) = wins.get(&format!("model.{k}")) {
                    let w: Vec<usize> = serde_json::from_value(w.clone())?;
                    seen.push((k, t.narrow(2, w[0], w[2])?.narrow(3, w[1], w[3])?));
                }
                Ok(())
            })?
            .clamp(0f32, 1f32)?; // as Esrgan::call

        let repeats = if tile["repeats"].as_bool() == Some(true) { "" } else { " (torch's own run did not repeat)" };
        report(&format!("tile {i} at {} {}{repeats}", tile["pos"], tile["size"]), &out, &get(&format!("tile{i}.out"))?)?;
        for (k, w) in seen {
            report(&format!("  model.{k} around the pixel"), &w, &get(&format!("tile{i}.model.{k}"))?)?;
        }
    }
    let image = get("image")?.permute((0, 3, 1, 2))?.contiguous()?;
    report("ImageUpscaleWithModel", &up.upscale(&image, nhwc)?.permute((0, 2, 3, 1))?, &get("result")?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_feather_matches_accumulated_masks_and_partial_tiles() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        // Offset each tile within a deterministic stream of finite [0, 1]
        // values. Exercise saturation, actual f32 rounding and nonzero offsets.
        let n = 3 * 2048 * 2048 + 65536;
        let mut word = 19u32;
        let samples = (0..n)
            .map(|index| {
                word = word.wrapping_mul(1664525).wrapping_add(1013904223);
                match index % 11 {
                    0 => 0.,
                    1 => 1.,
                    2 => f32::from_bits(0x3f7fffff),
                    3 => f32::from_bits(0x00800000),
                    _ => (word >> 8) as f32 * (1. / 16_777_216.),
                }
            })
            .collect::<Vec<_>>();
        let data = Tensor::from_vec(samples, n, &dev)?;
        let mut tested = 0;
        for edge in [1024usize, 1536] {
            let image = Tensor::zeros((1, 3, edge, edge), DType::F32, &dev)?;
            let draw = |compact: bool| -> Result<Tensor> {
                let mut i = 0;
                let result = Esrgan::tiled(&image, 4, compact, |src| {
                    let (_, _, h, w) = src.dims4()?;
                    i += 1;
                    Ok(data.narrow(0, i * 1217, 3 * h * w * 16)?.reshape((1, 3, h * 4, w * 4))?)
                })?;
                assert_eq!(i, if edge == 1024 { 9 } else { 16 });
                Ok(result)
            };
            let expected = draw(false)?;
            let actual = draw(true)?;
            assert!(crate::kernels::same_bits(&expected, &actual)?, "feather grid {edge}");
            tested += actual.elem_count();
            let invalid = crate::kernels::FeatherTile { top: 0, left: 1 };
            assert!(actual.inplace_op2(&image, &invalid).is_err());
        }
        assert_eq!(tested, 163_577_856);
        println!("ESRGAN feather values checked: {tested}");
        Ok(())
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_bands_cover_odd_widths_and_both_sides_of_seams() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (h, w) = (521, 7);
        let x = Tensor::from_vec((0..3 * h * w).map(|i| (i % 251) as f32 / 256.).collect::<Vec<_>>(), (1, 3, h, w), &dev)?;
        // Select the preceding, same and following row in each successive
        // color channel. Three convolutions reach three rows across the seam.
        let mut weight = vec![0_f32; 3 * 3 * 3 * 3];
        for c in 0..3 {
            weight[(c * 3 + c) * 9 + c * 3 + 1] = 1.;
        }
        let layer = Conv2d {
            w: Tensor::from_vec(weight, (3, 3, 3, 3), &dev)?,
            b: Some(Tensor::zeros(3, DType::F32, &dev)?),
            padding: 1,
            stride: 1,
        };
        let first = activated(&layer, crate::kernels::upsample2x(&x)?, false, None)?;
        let second = activated(&layer, first, false, None)?;
        let expected = run_conv(&layer, &second, false)?;
        let result = finish_bands(&x, &layer, &layer, &layer)?;
        assert!(crate::kernels::same_bits(&result, &expected)?);
        Ok(())
    }

    #[test]
    fn dense_checks_belong_to_individual_geometries() {
        let choices = DensePlans::new(DensePlan::Check);
        for shape in [[1, 160, 96, 96], [2, 160, 512, 512], [1, 160, 512, 32], [1, 128, 512, 64]] {
            assert!(choices.select(&shape).is_none());
        }
        choices.select(&[1, 160, 512, 64]).unwrap().set(DensePlan::Tuned);
        assert_eq!(choices.select(&[1, 160, 64, 512]).unwrap().get(), DensePlan::Check);
        assert_eq!(choices.full.get(), DensePlan::Check);
        let disabled = DensePlans::new(DensePlan::Standard);
        assert_eq!(disabled.select(&[1, 160, 512, 64]).unwrap().get(), DensePlan::Standard);
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_dense_plan_checks_the_first_full_tile() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let mut seed = 49u32;
        let mut make = |shape: &[usize], scale: f32| -> Result<Tensor> {
            let values: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / i32::MAX as f32 * scale
                })
                .collect();
            Ok(Tensor::from_vec(values, shape, &dev)?)
        };
        let plan = DensePlans::new(DensePlan::Check);
        let c = Conv2d { w: make(&[32, 160, 3, 3], 0.029)?, b: None, padding: 1, stride: 1 };
        let edge = make(&[1, 160, 32, 64], 1.0)?;
        let _ = dense_conv(&edge, &c, &plan)?;
        assert_eq!(plan.full.get(), DensePlan::Check);
        // A different spatial size has no tuned plan, even in the CUDA backend.
        assert!(crate::kernels::esrgan_dense_conv(&edge, &c.w)?.is_none());
        for scale in [1.3, 0.02] {
            let x = make(&[1, 160, 512, 512], scale)?;
            let reference = c.without_bias(&x)?;
            let candidate = dense_conv(&x, &c, &plan)?;
            assert!(crate::kernels::same_bits(&reference, &candidate)?);
            assert_ne!(plan.full.get(), DensePlan::Check);
        }
        let mut tuned = 0;
        for (h, w) in [(512, 64), (64, 512), (512, 96), (96, 512)] {
            let state = plan.select(&[1, 160, h, w]).unwrap();
            assert_eq!(state.get(), DensePlan::Check);
            for scale in [0.33, 1.25] {
                let x = make(&[1, 160, h, w], scale)?;
                let reference = c.without_bias(&x)?;
                let candidate = dense_conv(&x, &c, &plan)?;
                assert!(crate::kernels::same_bits(&reference, &candidate)?);
                assert_ne!(state.get(), DensePlan::Check);
            }
            tuned += usize::from(state.get() == DensePlan::Tuned);
        }
        eprintln!("SDXL tuned ESRGAN edge shapes: {tuned}");
        let pos = Tensor::from_vec(vec![0_f32; 513], 513, &dev)?;
        let mut changed = vec![0_f32; 513];
        changed[512] = -0.0;
        let neg = Tensor::from_vec(changed, 513, &dev)?;
        assert!(!crate::kernels::same_bits(&pos, &neg)?);
        Ok(())
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_dense_block_matches_each_residual() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let make = |n: usize| -> Result<Tensor> {
            let data: Vec<f32> = (0..n).map(|i| (((i * 37) % 101) as f32 - 50.0) / 4096.0).collect();
            Ok(Tensor::from_vec(data, n, &dev)?)
        };
        let mut convs = vec![];
        for i in 0..5 {
            let (input, output) = (64 + 32 * i, if i == 4 { 64 } else { 32 });
            convs.push(Conv2d {
                w: make(output * input * 9)?.reshape((output, input, 3, 3))?,
                b: Some(make(output)?),
                padding: 1,
                stride: 1,
            });
        }
        let block = Rdb { convs };
        let bits = |t: &Tensor| -> Result<Vec<u32>> { Ok(t.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f32::to_bits).collect()) };
        for (h, w) in [(32, 32), (19, 13)] {
            let start = make(64 * h * w)?.reshape((1, 64, h, w))?;
            let mut reference = start.clone();
            let scratch = Tensor::zeros((256, h, w), DType::F32, &dev)?;
            scratch.slice_set(&start.squeeze(0)?, 0, 0)?;
            scratch.slice_set(&start.squeeze(0)?, 0, 192)?;
            let prefix = scratch.narrow(0, 0, 64)?.unsqueeze(0)?;
            for _ in 0..2 {
                let skip = reference.clone();
                for i in 0..3 {
                    reference = block.forward(&reference, false)?;
                    if i == 2 {
                        reference = (reference.affine(0.2, 0.)? + &skip)?;
                    }
                    block.update_prefix(&scratch, 64, i == 2, &DensePlans::new(DensePlan::Standard))?;
                    assert_eq!(bits(&prefix)?, bits(&reference)?);
                }
                assert_eq!(bits(&scratch.narrow(0, 192, 64)?)?, bits(&reference)?);
            }
        }
        Ok(())
    }

    #[test]
    fn tile_copy_respects_planes_offsets_and_neighbors() -> Result<()> {
        let dst = Tensor::zeros((1, 2, 3, 4), DType::F32, &Device::Cpu)?;
        let src = Tensor::arange(1f32, 13f32, &Device::Cpu)?.reshape((1, 2, 2, 3))?.narrow(3, 1, 2)?;
        write_tile(&dst, &src, 1, 2)?;
        assert_eq!(
            dst.flatten_all()?.to_vec1::<f32>()?,
            [0., 0., 0., 0., 0., 0., 2., 3., 0., 0., 5., 6., 0., 0., 0., 0., 0., 0., 8., 9., 0., 0., 11., 12.]
        );
        assert!(write_tile(&dst, &src, 2, 2).is_err());
        assert!(write_tile(&dst, &src, 0, 3).is_err());
        Ok(())
    }
}
