//! The SDXL VAE (ldm layout), in bf16 like ComfyUI on an Ada card.

mod layout;

use crate::model::{Mapped, Source};
use crate::nn::{attention, Conv2d, GroupNorm};
use anyhow::Result;
use candle_core::{DType, Tensor};

struct Res {
    norm1: GroupNorm,
    conv1: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl Res {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_cl(x, false)
    }

    /// `cl` when x is channels-last memory in torch: GroupNorm hands back contiguous NCHW, so
    /// conv1 and conv2 run plain, but the shortcut conv takes x itself and runs channels-last, and
    /// x + h keeps x's layout (the first operand orders TensorIterator's output)
    fn forward_cl(&self, x: &Tensor, cl: bool) -> Result<Tensor> {
        let h = self.conv1.forward(&self.norm1.forward_silu(x)?)?;
        let h = {
            let activated = self.norm2.forward_silu(&h)?;
            drop(h);
            self.conv2.without_bias(&activated)?
        };
        let (x, bias) = match &self.shortcut {
            Some(c) if cl => (c.forward_nhwc(x)?, None),
            Some(c) => (c.without_bias(x)?, c.b.as_ref()),
            None => (x.clone(), None),
        };
        Ok(crate::kernels::residual_planes(&x, bias, &h, self.conv2.b.as_ref())?)
    }
}

struct AttnBlock {
    norm: GroupNorm,
    q: Conv2d,
    k: Conv2d,
    v: Conv2d,
    proj: Conv2d,
}

impl AttnBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let n = self.norm.forward(x)?;
        let a = Self::attend(&self.q.forward(&n)?, &self.k.forward(&n)?, &self.v.forward(&n)?)?;
        Ok(crate::kernels::add(x, &self.proj.forward(&a)?)?)
    }

    fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        pytorch_attention(q, k, v)
    }
}

/// ComfyUI's pytorch_attention (vae_attention on this box): q, k, v (b, c, h, w) as one head over
/// every pixel, (b, hw, c), through SDPA, back to (b, c, h, w). For bf16 that is torch's
/// mem-efficient kernel (flash attention stops at 256-wide heads, and so does cuDNN's on this card).
pub fn pytorch_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = q.dims4()?;
    let seq = |t: &Tensor| -> Result<Tensor> { Ok(t.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?) };
    let (q, k, v) = (seq(q)?, seq(k)?, seq(v)?);
    let a = if q.dtype() == DType::BF16 && q.device().is_cuda() {
        crate::kernels::torch_mem_eff_attention(&q, &k, &v, 1, crate::kernels::HeadLayout::Btk, None)?
    } else {
        attention(&q, &k, &v, 1, None)?
    };
    Ok(a.transpose(1, 2)?.reshape((b, c, h, w))?)
}

pub struct Decoder {
    layout: layout::Policy,
    post_quant: Conv2d,
    conv_in: Conv2d,
    mid1: Res,
    mid_attn: AttnBlock,
    mid2: Res,
    /// levels from the deepest up, each: its res blocks and an optional upsample conv
    up: Vec<(Vec<Res>, Option<Conv2d>)>,
    norm_out: GroupNorm,
    conv_out: Conv2d,
}

fn has(s: &Source, name: &str) -> bool {
    match (s.map)(name) {
        Mapped::Key(k) | Mapped::Rows(k, _, _) => s.file.has(&k),
    }
}

fn conv(s: &Source, p: &str) -> Result<Conv2d> {
    let w = s.weight(&format!("{p}.weight"))?;
    let k = w.dim(2)?;
    Ok(Conv2d { w, b: s.weight_opt(&format!("{p}.bias"))?, stride: 1, padding: k / 2 })
}

fn gn(s: &Source, p: &str) -> Result<GroupNorm> {
    Ok(GroupNorm { w: s.weight(&format!("{p}.weight"))?, b: s.weight(&format!("{p}.bias"))?, groups: 32, eps: 1e-6 })
}

fn res(s: &Source, p: &str) -> Result<Res> {
    Ok(Res {
        norm1: gn(s, &format!("{p}.norm1"))?,
        conv1: conv(s, &format!("{p}.conv1"))?,
        norm2: gn(s, &format!("{p}.norm2"))?,
        conv2: conv(s, &format!("{p}.conv2"))?,
        shortcut: if has(s, &format!("{p}.nin_shortcut.weight")) { Some(conv(s, &format!("{p}.nin_shortcut"))?) } else { None },
    })
}

impl Decoder {
    /// Restrict this layout to the measured cuDNN version and device names.
    /// In verification mode, compare each affected activation before continuing.
    pub(crate) fn with_layout(mut self, enabled: bool, verify: bool) -> Self {
        self.layout = layout::Policy::new(self.conv_in.w.device(), enabled, verify);
        self
    }
    pub fn load(s: &Source) -> Result<Self> {
        let mut levels = 0;
        while has(s, &format!("decoder.up.{levels}.block.0.conv1.weight")) {
            levels += 1;
        }
        let mut up = vec![];
        for i in (0..levels).rev() {
            let mut blocks = vec![];
            let mut j = 0;
            while has(s, &format!("decoder.up.{i}.block.{j}.conv1.weight")) {
                blocks.push(res(s, &format!("decoder.up.{i}.block.{j}"))?);
                j += 1;
            }
            let upsample = if has(s, &format!("decoder.up.{i}.upsample.conv.weight")) {
                Some(conv(s, &format!("decoder.up.{i}.upsample.conv"))?)
            } else {
                None
            };
            up.push((blocks, upsample));
        }
        Ok(Decoder {
            layout: layout::Policy::default(),
            post_quant: conv(s, "post_quant_conv")?,
            conv_in: conv(s, "decoder.conv_in")?,
            mid1: res(s, "decoder.mid.block_1")?,
            mid_attn: AttnBlock {
                norm: gn(s, "decoder.mid.attn_1.norm")?,
                q: conv(s, "decoder.mid.attn_1.q")?,
                k: conv(s, "decoder.mid.attn_1.k")?,
                v: conv(s, "decoder.mid.attn_1.v")?,
                proj: conv(s, "decoder.mid.attn_1.proj_out")?,
            },
            mid2: res(s, "decoder.mid.block_2")?,
            up,
            norm_out: gn(s, "decoder.norm_out")?,
            conv_out: conv(s, "decoder.conv_out")?,
        })
    }

    /// latents (already divided by the scale factor) -> pixels in [0, 1], f32
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        // process_output: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0), in f32
        let x = self.decode_raw(z)?;
        let x = x.affine(1.0, 1.0)?.broadcast_div(&Tensor::new(2f32, x.device())?)?;
        Ok(x.clamp(0f32, 1f32)?)
    }

    /// first_stage_model.decode as ComfyUI calls it, then `.to(float32)`: the decoder's bf16
    /// output in [-1, 1] before process_output
    pub fn decode_raw(&self, z: &Tensor) -> Result<Tensor> {
        crate::profile::scope("vae");
        let z = z.to_dtype(DType::BF16)?;
        let mut h = self.conv_in.forward(&self.post_quant.forward(&z)?)?;
        h = self.mid2.forward(&self.mid_attn.forward(&self.mid1.forward(&h)?)?)?;
        for (blocks, upsample) in &self.up {
            for b in blocks {
                h = self.layout.residual(b, &h, layout::Pass::Decode)?;
            }
            if let Some(c) = upsample {
                // CUDA's stream pool keeps freed blocks until a synchronize.
                // At the last large upsample, release the smaller workspaces
                // before asking for several full-resolution feature maps.
                let large = h.device().is_cuda() && h.elem_count() >= (128 << 20);
                if large {
                    h.device().synchronize()?;
                }
                if self.layout != layout::Policy::Standard && layout::can_expand(&h, c)? {
                    let control =
                        if self.layout == layout::Policy::Verify { Some(c.forward(&crate::kernels::upsample2x(&h)?)?) } else { None };
                    h = layout::expand(&h, c)?;
                    if let Some(v) = control {
                        anyhow::ensure!(crate::kernels::same_bits(&v, &h)?, "decoder expansion mismatch");
                        eprintln!("[engine] checked VAE expansion {}", v.elem_count());
                    }
                    static ACTIVE: std::sync::Once = std::sync::Once::new();
                    ACTIVE.call_once(|| eprintln!("[engine] selected BF16 VAE layout"));
                } else {
                    h = crate::kernels::upsample2x(&h)?;
                    h = c.forward(&h)?;
                }
                if large {
                    h.device().synchronize()?;
                }
            }
        }
        h = self.norm_out.forward_silu(&h)?;
        h = self.conv_out.forward(&h)?;
        Ok(h.to_dtype(DType::F32)?)
    }
}

/// comfy.utils.tiled_scale_multidim for 2-D tiles, on the host in f32 as ComfyUI blends them on its
/// intermediate device (the CPU). `x` is (b, c, h, w) row-major; `tile` is (rows, columns) as
/// tiled_scale(tile_x, tile_y) passes (tile_y, tile_x); `up` scales sizes and positions (8 for a
/// decode, 1/8 for an encode), each rounded half to even as Python's round. `f(b, y, x, th, tw)`
/// returns the function's output for that window of batch item `b`, (out_c, oh, ow) row-major.
/// Each tile's output is weighted by a mask whose first and last `round(overlap * up)` rows and
/// columns ramp by (t+1)/feather, multiplied in place in ComfyUI's order, and the sums are
/// divided by the summed masks; an input that fits one tile is the function's output unchanged.
#[allow(clippy::too_many_arguments)]
pub fn tiled_scale_host(
    b: usize,
    h: usize,
    w: usize,
    tile: (usize, usize),
    overlap: usize,
    up: f64,
    out_c: usize,
    f: &mut dyn FnMut(usize, usize, usize, usize, usize) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let rnd = |v: f64| -> usize { v.round_ties_even() as usize };
    let (oh, ow) = (rnd(h as f64 * up), rnd(w as f64 * up));
    let mut output = vec![0f32; b * out_c * oh * ow];
    // range(0, n - overlap, t - overlap) where the input is longer than the tile
    let positions = |n: usize, t: usize| -> Result<Vec<usize>> {
        if n <= t {
            return Ok(vec![0]);
        }
        anyhow::ensure!(t > overlap, "tiled_scale: an overlap of {overlap} leaves a tile of {t} no step");
        Ok((0..n - overlap).step_by(t - overlap).collect())
    };
    let feather = rnd(overlap as f64 * up);
    for bi in 0..b {
        let out = &mut output[bi * out_c * oh * ow..(bi + 1) * out_c * oh * ow];
        if h <= tile.0 && w <= tile.1 {
            let ps = f(bi, 0, 0, h, w)?;
            anyhow::ensure!(ps.len() == out.len(), "tiled_scale: a tile of {} values for {}", ps.len(), out.len());
            out.copy_from_slice(&ps);
            continue;
        }
        let mut div = vec![0f32; oh * ow];
        let (ys, xs) = (positions(h, tile.0)?, positions(w, tile.1)?);
        for &py in &ys {
            for &px in &xs {
                let y0 = py.min(h - overlap);
                let x0 = px.min(w - overlap);
                let (th, tw) = (tile.0.min(h - y0), tile.1.min(w - x0));
                let (uy, ux) = (rnd(y0 as f64 * up), rnd(x0 as f64 * up));
                let ps = f(bi, y0, x0, th, tw)?;
                let (ph, pw) = (rnd(th as f64 * up), rnd(tw as f64 * up));
                anyhow::ensure!(ph * pw * out_c == ps.len(), "tiled_scale: a tile of {} values for {out_c}x{ph}x{pw}", ps.len());
                // mask.narrow(d, t, 1).mul_(a) and mask.narrow(d, n - 1 - t, 1).mul_(a), rows first
                let mut mask = vec![1f32; ph * pw];
                if feather < ph {
                    for t in 0..feather {
                        let a = ((t + 1) as f64 / feather as f64) as f32;
                        for r in [t, ph - 1 - t] {
                            mask[r * pw..(r + 1) * pw].iter_mut().for_each(|m| *m *= a);
                        }
                    }
                }
                if feather < pw {
                    for t in 0..feather {
                        let a = ((t + 1) as f64 / feather as f64) as f32;
                        for r in 0..ph {
                            mask[r * pw + t] *= a;
                            mask[r * pw + pw - 1 - t] *= a;
                        }
                    }
                }
                let ly = ph.min(oh - uy);
                let lx = pw.min(ow - ux);
                // o.add_(ps_view * mask_view); o_d.add_(mask_view)
                for c in 0..out_c {
                    for y in 0..ly {
                        let o = &mut out[(c * oh + uy + y) * ow + ux..][..lx];
                        let p = &ps[(c * ph + y) * pw..][..lx];
                        let m = &mask[y * pw..][..lx];
                        for i in 0..lx {
                            o[i] += p[i] * m[i];
                        }
                    }
                }
                for y in 0..ly {
                    let d = &mut div[(uy + y) * ow + ux..][..lx];
                    for (d, m) in d.iter_mut().zip(&mask[y * pw..][..lx]) {
                        *d += *m;
                    }
                }
            }
        }
        // out.div_(out_div)
        for c in 0..out_c {
            for (o, d) in out[c * oh * ow..(c + 1) * oh * ow].iter_mut().zip(&div) {
                *o /= *d;
            }
        }
    }
    Ok(output)
}

/// VAE.decode_tiled_ for the SDXL VAE: tiled_scale with tiles of (tile_y * 2, tile_x / 2),
/// (tile_y / 2, tile_x * 2) and (tile_y, tile_x) latent pixels, summed in that order, divided by
/// 3.0 and then process_output, all in f32 on the host. `dec(y, x, th, tw, b)` is the decoder's
/// raw f32 output for a window of batch item b. Returns (b, 3, h * 8, w * 8) row-major.
pub fn decode_tiled_host(
    b: usize,
    h: usize,
    w: usize,
    tile_x: usize,
    tile_y: usize,
    overlap: usize,
    dec: &mut dyn FnMut(usize, usize, usize, usize, usize) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut sum = tiled_scale_host(b, h, w, (tile_y * 2, tile_x / 2), overlap, 8.0, 3, dec)?;
    for tile in [(tile_y / 2, tile_x * 2), (tile_y, tile_x)] {
        let next = tiled_scale_host(b, h, w, tile, overlap, 8.0, 3, dec)?;
        sum.iter_mut().zip(&next).for_each(|(s, n)| *s += *n);
    }
    // / 3.0, then image.add_(1.0).div_(2.0).clamp_(0.0, 1.0)
    for v in sum.iter_mut() {
        *v = ((*v / 3.0f32 + 1.0f32) / 2.0f32).clamp(0.0, 1.0);
    }
    Ok(sum)
}

/// VAE.encode_tiled_ for the SDXL VAE: tiled_scale at 1/8 with tiles of (tile_y, tile_x),
/// (tile_y / 2, tile_x * 2) and (tile_y * 2, tile_x / 2) pixels and `overlap` pixels, added in that
/// order and divided by 3.0, in f32 on the host. `enc(b, y, x, th, tw)` is the posterior mean for
/// a window of batch item b. Returns (b, 4, h / 8, w / 8) row-major.
pub fn encode_tiled_host(
    b: usize,
    h: usize,
    w: usize,
    tile_x: usize,
    tile_y: usize,
    overlap: usize,
    enc: &mut dyn FnMut(usize, usize, usize, usize, usize) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut sum = tiled_scale_host(b, h, w, (tile_y, tile_x), overlap, 0.125, 4, enc)?;
    for tile in [(tile_y / 2, tile_x * 2), (tile_y * 2, tile_x / 2)] {
        let next = tiled_scale_host(b, h, w, tile, overlap, 0.125, 4, enc)?;
        sum.iter_mut().zip(&next).for_each(|(s, n)| *s += *n);
    }
    // samples /= 3.0
    sum.iter_mut().for_each(|v| *v /= 3.0f32);
    Ok(sum)
}

/// The SDXL VAE encoder (ldm layout) and quant_conv; returns the posterior's mean, as
/// ComfyUI's DiagonalGaussianRegularizer(sample=False) does.
pub struct Encoder {
    layout: layout::Policy,
    conv_in: Conv2d,
    /// per level: res blocks, then a stride-2 downsample conv (padded 0,1,0,1) except the last
    down: Vec<(Vec<Res>, Option<Conv2d>)>,
    mid1: Res,
    mid_attn: AttnBlock,
    mid2: Res,
    norm_out: GroupNorm,
    conv_out: Conv2d,
    quant: Conv2d,
}

impl Encoder {
    pub(crate) fn with_layout(mut self, enabled: bool, verify: bool) -> Self {
        self.layout = layout::Policy::new(self.conv_in.w.device(), enabled, verify);
        self
    }

    pub fn load(s: &Source) -> Result<Self> {
        let mut down = vec![];
        let mut i = 0;
        while has(s, &format!("encoder.down.{i}.block.0.conv1.weight")) {
            let mut blocks = vec![];
            let mut j = 0;
            while has(s, &format!("encoder.down.{i}.block.{j}.conv1.weight")) {
                blocks.push(res(s, &format!("encoder.down.{i}.block.{j}"))?);
                j += 1;
            }
            let ds = if has(s, &format!("encoder.down.{i}.downsample.conv.weight")) {
                let mut c = conv(s, &format!("encoder.down.{i}.downsample.conv"))?;
                c.stride = 2;
                c.padding = 0;
                Some(c)
            } else {
                None
            };
            down.push((blocks, ds));
            i += 1;
        }
        Ok(Encoder {
            layout: layout::Policy::default(),
            conv_in: conv(s, "encoder.conv_in")?,
            down,
            mid1: res(s, "encoder.mid.block_1")?,
            mid_attn: AttnBlock {
                norm: gn(s, "encoder.mid.attn_1.norm")?,
                q: conv(s, "encoder.mid.attn_1.q")?,
                k: conv(s, "encoder.mid.attn_1.k")?,
                v: conv(s, "encoder.mid.attn_1.v")?,
                proj: conv(s, "encoder.mid.attn_1.proj_out")?,
            },
            mid2: res(s, "encoder.mid.block_2")?,
            norm_out: gn(s, "encoder.norm_out")?,
            conv_out: conv(s, "encoder.conv_out")?,
            quant: conv(s, "quant_conv")?,
        })
    }

    /// pixels (b, 3, h, w) in [0, 1], f32 -> latent mean (b, 4, h/8, w/8), f32, unscaled.
    /// `nhwc` when ComfyUI holds the picture as NHWC memory (a LoadImage's): torch then keeps the
    /// residual stream channels-last (x * 2 - 1, the casts, pads and residual adds all keep it), so
    /// conv_in, the shortcut convs and the downsample convs run on cuDNN's NHWC engines, while
    /// convs after a GroupNorm normally run in planar order. The optional VAE layout
    /// reorders only measured full-resolution blocks with identity shortcuts.
    pub fn encode(&self, pixels: &Tensor, nhwc: bool) -> Result<Tensor> {
        crate::profile::scope("vae");
        // process_input: x * 2 - 1 in f32, then the VAE's dtype
        let x = pixels.affine(2.0, 0.0)?.affine(1.0, -1.0)?.to_dtype(DType::BF16)?;
        let run = |c: &Conv2d, t: &Tensor| -> Result<Tensor> { Ok(if nhwc { c.forward_nhwc(t)? } else { c.forward(t)? }) };
        let mut h = run(&self.conv_in, &x)?;
        for (blocks, ds) in &self.down {
            for b in blocks {
                h = self.layout.residual(b, &h, layout::Pass::Encode { nhwc })?;
            }
            if let Some(c) = ds {
                h = run(c, &h.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?)?;
            }
        }
        h = self.mid2.forward_cl(&self.mid_attn.forward(&self.mid1.forward_cl(&h, nhwc)?)?, nhwc)?;
        let h = self.conv_out.forward(&self.norm_out.forward_silu(&h)?)?;
        let moments = self.quant.forward(&h)?;
        let c = moments.dim(1)? / 2;
        Ok(moments.narrow(1, 0, c)?.to_dtype(DType::F32)?)
    }
}

/// The decoder block by block against refs/sdxl_vae_ref.py (the README lighthouse graph's
/// decode), each block on ComfyUI's input for it, then op by op inside the first middle res block
/// and the middle attention, and the whole decode from the KSampler's latent.
pub fn debug_vae(ckpt: &std::path::Path, refs: &std::path::Path, dev: &candle_core::Device) -> Result<()> {
    use anyhow::Context;
    let file = crate::model::File::open(ckpt)?;
    let src = Source {
        file: &file,
        map: crate::model::vae_map(),
        loras: vec![],
        lora_prefix: "",
        compute: DType::BF16,
        dtype: DType::BF16,
        dev,
        patching: Default::default(),
    };
    let dec = Decoder::load(&src)?;
    let r = unsafe { candle_core::safetensors::MmapedSafetensors::new(refs)? };
    let get = |n: &str| -> Result<Tensor> { r.load(n, dev).with_context(|| format!("no {n} in the capture")) };
    let bf = |n: &str| -> Result<Tensor> { Ok(get(n)?.to_dtype(DType::BF16)?) };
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
    let z = dec.post_quant.forward(&bf("ksampler.latent")?)?;
    report("post_quant_conv (the latent in bf16)", &z, &get("decoder.z")?)?;
    report("conv_in", &dec.conv_in.forward(&bf("conv_in.in")?)?, &get("conv_in")?)?;
    report("mid.block_1", &dec.mid1.forward(&bf("mid.block_1.in")?)?, &get("mid.block_1")?)?;
    report("mid.attn_1", &dec.mid_attn.forward(&bf("mid.attn_1.in")?)?, &get("mid.attn_1")?)?;
    report("mid.block_2", &dec.mid2.forward(&bf("mid.block_2.in")?)?, &get("mid.block_2")?)?;
    let levels = dec.up.len();
    for (li, (blocks, upsample)) in dec.up.iter().enumerate() {
        let i = levels - 1 - li;
        for (j, b) in blocks.iter().enumerate() {
            let n = format!("up.{i}.block.{j}");
            report(&n, &b.forward(&bf(&format!("{n}.in"))?)?, &get(&n)?)?;
        }
        if let Some(c) = upsample {
            let n = format!("up.{i}.upsample");
            let x = bf(&format!("{n}.in"))?;
            let (_, _, hh, ww) = x.dims4()?;
            let up = x.upsample_nearest2d(hh * 2, ww * 2)?;
            if i == 3 {
                report("up.3.upsample: nearest x2", &up, &get("up.3.upsample.conv.in")?)?;
            }
            report(&n, &c.forward(&up)?, &get(&n)?)?;
        }
    }
    report("norm_out", &dec.norm_out.forward(&bf("norm_out.in")?)?, &get("norm_out")?)?;
    report("SiLU (on their norm_out)", &crate::kernels::torch_silu(&bf("norm_out")?)?, &get("conv_out.in")?)?;
    report("norm_out + SiLU fused", &dec.norm_out.forward_silu(&bf("norm_out.in")?)?, &get("conv_out.in")?)?;
    report("conv_out (their SiLU)", &dec.conv_out.forward(&bf("conv_out.in")?)?, &get("conv_out")?)?;
    // inside mid.block_1
    let m = &dec.mid1;
    report("res: norm1 (GroupNorm)", &m.norm1.forward(&bf("mid.block_1.norm1.in")?)?, &get("mid.block_1.norm1")?)?;
    report("res: SiLU (on their norm1)", &crate::kernels::torch_silu(&bf("mid.block_1.norm1")?)?, &get("mid.block_1.conv1.in")?)?;
    report("res: conv1 (their SiLU)", &m.conv1.forward(&bf("mid.block_1.conv1.in")?)?, &get("mid.block_1.conv1")?)?;
    report("res: norm2 (GroupNorm)", &m.norm2.forward(&bf("mid.block_1.norm2.in")?)?, &get("mid.block_1.norm2")?)?;
    report("res: conv2 (their SiLU)", &m.conv2.forward(&bf("mid.block_1.conv2.in")?)?, &get("mid.block_1.conv2")?)?;
    // inside the attention
    let a = &dec.mid_attn;
    report("attn: norm", &a.norm.forward(&bf("mid.attn_1.norm.in")?)?, &get("mid.attn_1.norm")?)?;
    report("attn: q", &a.q.forward(&bf("mid.attn_1.norm")?)?, &get("mid.attn_1.q")?)?;
    report("attn: k", &a.k.forward(&bf("mid.attn_1.norm")?)?, &get("mid.attn_1.k")?)?;
    report("attn: v", &a.v.forward(&bf("mid.attn_1.norm")?)?, &get("mid.attn_1.v")?)?;
    let att = AttnBlock::attend(&bf("mid.attn_1.q")?, &bf("mid.attn_1.k")?, &bf("mid.attn_1.v")?)?;
    report("attn: SDPA (their q, k, v)", &att, &get("mid.attn_1.proj_out.in")?)?;
    report("attn: proj_out", &a.proj.forward(&bf("mid.attn_1.proj_out.in")?)?, &get("mid.attn_1.proj_out")?)?;
    // the whole decode
    let img = dec.decode(&get("ksampler.latent")?)?;
    report("decode (from the KSampler latent)", &img, &get("vae_decode.image")?.permute((0, 3, 1, 2))?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::tiled_scale_host;

    /// FNV-1a over the f32s' little-endian bytes, as the reference script hashes them
    fn fnv(v: &[f32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for b in v.iter().flat_map(|x| x.to_le_bytes()) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// (i * 37 % 101) / 101 - 0.5 in f32, as torch computes it
    fn input(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i * 37 % 101) as f32 / 101.0 - 0.5).collect()
    }

    /// Against comfy.utils.tiled_scale_multidim on the CPU (ComfyUI 0.39.0, torch 2.11), with a
    /// function whose output depends on the tile's shape so that the blend shows: an x2 nearest
    /// upscale, and a 1/8 decimation of the first two channels, each times
    /// 1 + 0.013 * rows + 0.007 * columns
    #[test]
    fn tiled_scale_matches_comfyui() {
        let x = input(2 * 13 * 17);
        for ((th, tw), ov, want) in [
            ((5, 6), 2, 0x5b87d9a9e2c4aeeau64),
            ((4, 9), 1, 0x8725808fe377f8f9),
            ((13, 17), 3, 0xf261031678b4857d),
            ((6, 4), 0, 0xa682a22f352a9a4d),
            // a feather of 6 on tiles of 10 and 12 output rows or columns: ramps of k/6, and the
            // middle rows or columns multiplied by both ends' ramps
            ((5, 6), 3, 0x68bd332ef92af040),
            ((7, 5), 3, 0xabe51117192c09ec),
        ] {
            let mut up = |_: usize, y: usize, x0: usize, h: usize, w: usize| -> anyhow::Result<Vec<f32>> {
                let k = (1.0 + 0.013 * h as f64 + 0.007 * w as f64) as f32;
                let mut out = Vec::with_capacity(2 * 4 * h * w);
                for c in 0..2 {
                    for r in 0..2 * h {
                        for q in 0..2 * w {
                            out.push(x[(c * 13 + y + r / 2) * 17 + x0 + q / 2] * k);
                        }
                    }
                }
                Ok(out)
            };
            let got = tiled_scale_host(1, 13, 17, (th, tw), ov, 2.0, 2, &mut up).unwrap();
            assert_eq!(fnv(&got), want, "tile {th}x{tw}, overlap {ov}");
        }
        let x = input(3 * 48 * 40);
        for ((th, tw), ov, want) in [((16, 24), 8, 0x950f7803d1e24893u64), ((32, 8), 0, 0x5046e31c42ee944c)] {
            let mut down = |_: usize, y: usize, x0: usize, h: usize, w: usize| -> anyhow::Result<Vec<f32>> {
                let k = (1.0 + 0.013 * h as f64 + 0.007 * w as f64) as f32;
                let mut out = vec![];
                for c in 0..2 {
                    for r in (0..h).step_by(8) {
                        for q in (0..w).step_by(8) {
                            out.push(x[(c * 48 + y + r) * 40 + x0 + q] * k);
                        }
                    }
                }
                Ok(out)
            };
            let got = tiled_scale_host(1, 48, 40, (th, tw), ov, 0.125, 2, &mut down).unwrap();
            assert_eq!(got.len(), 2 * 6 * 5);
            assert_eq!(fnv(&got), want, "tile {th}x{tw}, overlap {ov}");
        }
    }
}
