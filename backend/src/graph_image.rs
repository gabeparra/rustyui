//! Nodes that move, combine or show pictures, and the primitive value nodes, each as ComfyUI
//! defines it: ImageInvert, ImageBatch, EmptyImage, PreviewImage, ConditioningZeroOut and
//! ImagePadForOutpaint (nodes.py), ImageCrop, RepeatImageBatch, ImageFlip and ImageRotate
//! (comfy_extras/nodes_images.py), PrimitiveString, PrimitiveInt, PrimitiveFloat and
//! PrimitiveBoolean (comfy_extras/nodes_primitive.py), LatentComposite, LatentFlip, LatentRotate,
//! LatentCrop, LatentBlend and RepeatLatentBatch (nodes.py), and LatentAdd, LatentSubtract and
//! LatentMultiply (comfy_extras/nodes_latent.py).
//!
//! ComfyUI holds an IMAGE as f32 on the CPU, (N, H, W, C). Here it is (N, C, H, W) on the card;
//! what these nodes compute is the same f32 arithmetic either way, or no arithmetic at all.

use super::*;

/// The nodes this file runs
pub const IMAGE_NODES: &[&str] = &[
    "ImageInvert",
    "ImageBlend",
    "ImageBatch",
    "EmptyImage",
    "PreviewImage",
    "ImageCrop",
    "RepeatImageBatch",
    "ImageFlip",
    "ImageRotate",
    "ConditioningZeroOut",
    "PrimitiveString",
    "PrimitiveInt",
    "PrimitiveFloat",
    "PrimitiveBoolean",
    "LatentComposite",
    "ImageCompositeMasked",
    "LatentCompositeMasked",
    "ImagePadForOutpaint",
    "LatentFlip",
    "LatentRotate",
    "LatentCrop",
    "LatentBlend",
    "LatentAdd",
    "LatentSubtract",
    "LatentMultiply",
    "RepeatLatentBatch",
    "LatentFromBatch",
    "LatentBatch",
    "BatchLatentsNode",
    "LatentBatchSeedBehavior",
];

/// rot90 over the last two dimensions of an (n, c, h, w) value, from the width axis towards the
/// height axis as torch.rot90(x, k, dims=[3, 2]) turns it: what ImageRotate (dims=[2, 1] on NHWC)
/// and LatentRotate both do
fn rot90_wh(x: &Tensor, rotation: &str) -> Result<Tensor> {
    Ok(if rotation.starts_with("90") {
        x.flip(&[2])?.transpose(2, 3)?
    } else if rotation.starts_with("180") {
        x.flip(&[2, 3])?
    } else if rotation.starts_with("270") {
        x.flip(&[3])?.transpose(2, 3)?
    } else {
        x.clone()
    })
}

/// f(a, b) value by value over two f32 values of one shape, on the CPU: Rust rounds each
/// operation as torch's CPU kernels do (no fused multiply-add), so `a * ka + b * kb` is torch's
/// `a * ka + b * kb` on ComfyUI's CPU latents and conditioning
fn zip_f32(a: &Tensor, b: &Tensor, dev: &Device, f: impl Fn(f32, f32) -> f32) -> Result<Tensor> {
    anyhow::ensure!(a.dims() == b.dims(), "shapes {:?} and {:?}", a.dims(), b.dims());
    let av: Vec<f32> = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let bv: Vec<f32> = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    Ok(Tensor::from_vec(av.iter().zip(&bv).map(|(&x, &y)| f(x, y)).collect::<Vec<f32>>(), a.dims(), dev)?)
}

/// comfy_extras/nodes_mask.py composite() on (b, c, h, w) f32 values: `src` (resized to `dst` by
/// F.interpolate bilinear with `resize`, then repeated to its batch) pasted at (x, y) // `mult`
/// through `mask` (bilinear to the source's size and repeated to the batch, or ones), as
/// mask * source + (1 - mask) * destination with each product rounded
fn composite(dst: &Tensor, src: &Tensor, x: usize, y: usize, mask: Option<&Tensor>, mult: usize, resize: bool) -> Result<Vec<f32>> {
    let (b, c, h, w) = dst.dims4()?;
    let (sb, _, sh0, sw0) = src.dims4()?;
    let mut d: Vec<f32> = dst.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let mut sv: Vec<f32> = src.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let (mut sh, mut sw) = (sh0, sw0);
    if resize {
        let mut out = Vec::with_capacity(sb * c * h * w);
        for i in 0..sb {
            out.extend(bilinear_planes(&sv[i * c * sh * sw..(i + 1) * c * sh * sw], c, sh, sw, h, w));
        }
        (sv, sh, sw) = (out, h, w);
    }
    let sv = repeat_to_batch(&sv, c * sh * sw, b);
    // x = max(-sw * mult, min(x, w * mult)) and left = x // mult, for x of at least 0
    let (x, y) = (x.min(w * mult) / mult, y.min(h * mult) / mult);
    let mv: Vec<f32> = match mask {
        Some(m) => {
            let (mh, mw) = (m.dim(m.rank() - 2)?, m.dim(m.rank() - 1)?);
            let v: Vec<f32> = m.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let n = v.len() / (mh * mw);
            let mut out = Vec::with_capacity(n * sh * sw);
            for i in 0..n {
                out.extend(bilinear_planes(&v[i * mh * mw..(i + 1) * mh * mw], 1, mh, mw, sh, sw));
            }
            repeat_to_batch(&out, sh * sw, b)
        }
        None => vec![1f32; b * sh * sw],
    };
    let (vh, vw) = ((h - y).min(sh), (w - x).min(sw));
    for i in 0..b {
        for ch in 0..c {
            for r in 0..vh {
                for q in 0..vw {
                    let m = mv[(i * sh + r) * sw + q];
                    let a = m * sv[((i * c + ch) * sh + r) * sw + q];
                    let p = &mut d[((i * c + ch) * h + y + r) * w + x + q];
                    let bb = (1.0f32 - m) * *p;
                    *p = a + bb;
                }
            }
        }
    }
    Ok(d)
}

/// comfy.utils.repeat_to_batch_size for (n, ...) values `per` long each: the first `b` items,
/// repeated as often as it takes
fn repeat_to_batch(v: &[f32], per: usize, b: usize) -> Vec<f32> {
    let n = v.len() / per.max(1);
    (0..b).flat_map(|i| v[(i % n) * per..(i % n + 1) * per].iter().copied()).collect()
}

/// F.interpolate bilinear (CPU, align_corners False) of `ch` planes of h x w to oh x ow
/// (resample::resize_bilinear, which takes three interleaved channels, one plane at a time)
fn bilinear_planes(v: &[f32], ch: usize, h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(ch * oh * ow);
    for c in 0..ch {
        let rgb: Vec<f32> = v[c * h * w..(c + 1) * h * w].iter().flat_map(|&x| [x, x, x]).collect();
        out.extend(crate::resample::resize_bilinear(&rgb, w, h, ow, oh).chunks(3).map(|p| p[0]));
    }
    out
}

/// ImagePadForOutpaint's mask over the picture's own h x w pixels (the grown border is all ones):
/// with a feather narrower than half the picture each way, a pixel within `feather` of a side that
/// grows (left, top, right, bottom) gets ((feather - d) / feather)^2, worked out in f64 as Python
/// divides and multiplies and then stored as f32; every other pixel 0
fn outpaint_mask(h: usize, w: usize, sides: [usize; 4], feather: usize) -> Vec<f32> {
    let [left, top, right, bottom] = sides;
    let mut t = vec![0f32; h * w];
    if feather > 0 && feather * 2 < h && feather * 2 < w {
        for i in 0..h {
            for j in 0..w {
                let dt = if top != 0 { i } else { h };
                let db = if bottom != 0 { h - i } else { h };
                let dl = if left != 0 { j } else { w };
                let dr = if right != 0 { w - j } else { w };
                let d = dt.min(db).min(dl).min(dr);
                if d < feather {
                    let v = (feather - d) as f64 / feather as f64;
                    t[i * w + j] = (v * v) as f32;
                }
            }
        }
    }
    t
}

/// PreviewImage's file name: ComfyUI's prefix with the five letters a node instance draws once
/// (random.choice over its own 26-letter string, which has two p's and no w)
fn preview_prefix() -> String {
    use std::sync::OnceLock;
    static LETTERS: OnceLock<String> = OnceLock::new();
    let letters = LETTERS.get_or_init(|| {
        let alphabet = b"abcdefghijklmnopqrstupvxyz";
        let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
        (0..5)
            .map(|_| {
                // xorshift64: any five letters do, the name only has to differ between runs
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                alphabet[(seed % alphabet.len() as u64) as usize] as char
            })
            .collect()
    });
    format!("ComfyUI_temp_{letters}")
}

impl Engine {
    /// The folder PreviewImage writes to: `temp` beside the models folder, as ComfyUI keeps it
    pub fn temp_dir(&self) -> PathBuf {
        self.models.parent().unwrap_or(&self.models).join("temp")
    }

    /// An SDXL LATENT input: its samples and its noise mask, which the latent nodes here hand on
    /// unchanged, as ComfyUI's samples.copy() keeps it
    fn sdxl_latent(&mut self, inp: &serde_json::Map<String, Value>, name: &str, class: &str) -> Result<Latent> {
        let Val::Latent(l) = self.input(inp, name)? else { bail!("{class}: {name} is not an SDXL latent") };
        anyhow::ensure!(l.z.rank() == 4, "{class}: a latent of shape {:?} is not implemented yet", l.z.dims());
        Ok(l)
    }

    /// The nodes of this file, or None for another class
    pub(super) fn image_node(&mut self, class: &str, inp: &serde_json::Map<String, Value>) -> Result<Option<Vec<Val>>> {
        let dev = self.dev.clone();
        let image = |e: &mut Engine, name: &str| -> Result<Tensor> {
            match e.input(inp, name)? {
                Val::Image(t) => Ok(t),
                _ => bail!("{class}: {name} is not an image"),
            }
        };
        Ok(Some(match class {
            "ImageInvert" => {
                // 1.0 - image (a fourth channel would be alpha, kept as it is; no node here makes one)
                let img = image(self, "image")?;
                anyhow::ensure!(img.dim(1)? == 3, "ImageInvert: a picture with {} channels is not implemented yet", img.dim(1)?);
                vec![Val::Image((img.ones_like()? - img)?)]
            }
            "ImageBlend" => {
                // comfy_extras/nodes_post_processing.py Blend, in f32 on the CPU where ComfyUI holds
                // its pictures: image2 brought to image1's size by common_upscale (bicubic, centre
                // crop) when their shapes differ, the mode's picture, then
                // clamp(image1 * (1 - blend_factor) + blended * blend_factor, 0, 1), each Python
                // float rounded to f32 before it multiplies (torch's CPU scalar ops). soft_light's
                // sqrt is torch's, MKL's vmsSqrt.
                let (a, b) = (image(self, "image1")?, image(self, "image2")?);
                let f = self.float_arg(inp, "blend_factor")?;
                let mode = self.text_arg(inp, "blend_mode")?;
                let (na, ca, h, w) = a.dims4()?;
                let (nb, cb, hb, wb) = b.dims4()?;
                anyhow::ensure!(ca == 3 && cb == 3, "ImageBlend: pictures with an alpha channel are not implemented yet");
                anyhow::ensure!(na == nb || na == 1 || nb == 1, "ImageBlend: batches of {na} and {nb} pictures do not broadcast");
                let b = if (hb, wb) == (h, w) { b } else { super::util_nodes::latent_upscale(&b, w, h, "bicubic", "center")? };
                let av: Vec<f32> = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let bv: Vec<f32> = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let roots = if mode == "soft_light" { crate::torchcpu::sqrt_f32(&av) } else { vec![] };
                let (k1, k2) = ((1.0 - f) as f32, f as f32);
                let per = 3 * h * w;
                let n = na.max(nb);
                let mut out = Vec::with_capacity(n * per);
                for i in 0..n {
                    let (ia, ib) = ((i % na) * per, (i % nb) * per);
                    for j in 0..per {
                        let (x, y) = (av[ia + j], bv[ib + j]);
                        let blended = match mode.as_str() {
                            "normal" => y,
                            "multiply" => x * y,
                            "screen" => 1.0 - (1.0 - x) * (1.0 - y),
                            "overlay" if x <= 0.5 => 2.0 * x * y,
                            "overlay" => 1.0 - 2.0 * (1.0 - x) * (1.0 - y),
                            "soft_light" if y <= 0.5 => x - (1.0 - 2.0 * y) * x * (1.0 - x),
                            "soft_light" => {
                                // g(x): ((16x - 12)x + 4)x up to 0.25, sqrt above
                                let g = if x <= 0.25 { ((16.0 * x - 12.0) * x + 4.0) * x } else { roots[ia + j] };
                                x + (2.0 * y - 1.0) * (g - x)
                            }
                            "difference" => x - y,
                            other => bail!("ImageBlend: unknown blend_mode {other:?}"),
                        };
                        out.push((x * k1 + blended * k2).clamp(0.0, 1.0));
                    }
                }
                vec![Val::Image(Tensor::from_vec(out, (n, 3, h, w), &dev)?)]
            }
            "ImageBatch" => {
                // the second picture takes the first one's size (common_upscale, bilinear, the
                // middle of it at the first one's aspect), then both in one batch
                let (a, b) = (image(self, "image1")?, image(self, "image2")?);
                let (_, ca, h, w) = a.dims4()?;
                let (nb, cb, hb, wb) = b.dims4()?;
                anyhow::ensure!(ca == 3 && cb == 3, "ImageBatch: pictures with an alpha channel are not implemented yet");
                let b = if (hb, wb) == (h, w) {
                    b
                } else {
                    let px: Vec<f32> = b.permute((0, 2, 3, 1))?.flatten_all()?.to_vec1()?;
                    let one = hb * wb * 3;
                    let mut out = Vec::with_capacity(nb * h * w * 3);
                    for i in 0..nb {
                        out.extend(crate::ltx_video::upscale_center_bilinear(&px[i * one..(i + 1) * one], wb, hb, w, h));
                    }
                    Tensor::from_vec(out, (nb, h, w, 3), &dev)?.permute((0, 3, 1, 2))?.contiguous()?
                };
                vec![Val::Image(Tensor::cat(&[&a, &b], 0)?)]
            }
            "EmptyImage" => {
                // one colour, each channel its byte / 255 as Python divides (f64), then f32
                let (w, h, n) = (self.int_arg(inp, "width")?, self.int_arg(inp, "height")?, self.int_arg(inp, "batch_size")?);
                let color = self.int_arg(inp, "color")?;
                anyhow::ensure!(w >= 1 && h >= 1 && n >= 1, "EmptyImage: {n} pictures of {w}x{h}");
                let channel = |shift: usize| -> Result<Tensor> {
                    let v = (((color >> shift) & 0xFF) as f64 / 255.0) as f32;
                    Ok(Tensor::full(v, (n, 1, h, w), &dev)?)
                };
                vec![Val::Image(Tensor::cat(&[channel(16)?, channel(8)?, channel(0)?], 1)?)]
            }
            "PreviewImage" => {
                // SaveImage into the temp folder, under a name of its own
                let img = image(self, "images")?;
                let graph = image::ascii_json(&Value::Object(self.graph.clone()));
                let saved = image::save_png(&img, &self.temp_dir(), &preview_prefix(), &graph, &self.pnginfo)?;
                self.saved.extend(saved);
                vec![]
            }
            "ImageCrop" => {
                // image[:, y:y + height, x:x + width], the corner held inside the picture and the
                // far edges cut at its border, as a Python slice cuts them
                let img = image(self, "image")?;
                let (_, _, h, w) = img.dims4()?;
                let (cw, ch) = (self.int_arg(inp, "width")?, self.int_arg(inp, "height")?);
                let (x, y) = (self.int_arg(inp, "x")?.min(w - 1), self.int_arg(inp, "y")?.min(h - 1));
                let (cw, ch) = (cw.min(w - x), ch.min(h - y));
                anyhow::ensure!(cw >= 1 && ch >= 1, "ImageCrop: nothing left of the picture");
                vec![Val::Image(img.narrow(2, y, ch)?.narrow(3, x, cw)?.contiguous()?)]
            }
            "RepeatImageBatch" => {
                let img = image(self, "image")?;
                let amount = self.int_arg(inp, "amount")?.max(1);
                vec![Val::Image(img.repeat((amount, 1, 1, 1))?)]
            }
            "ImageFlip" => {
                // "x-axis: vertically" turns the rows over, "y-axis: horizontally" the columns
                let img = image(self, "image")?;
                let method = self.text_arg(inp, "flip_method")?;
                let dim = match method.chars().next() {
                    Some('x') => 2,
                    Some('y') => 3,
                    _ => bail!("ImageFlip: flip_method {method:?}"),
                };
                vec![Val::Image(img.flip(&[dim])?.contiguous()?)]
            }
            "ImageRotate" => {
                // torch.rot90(image, k, dims=[2, 1]) on (N, H, W, C): from the width axis towards
                // the height axis, k quarter turns
                let img = image(self, "image")?;
                let rotation = self.text_arg(inp, "rotation")?;
                vec![Val::Image(rot90_wh(&img, &rotation)?.contiguous()?)]
            }
            "ConditioningZeroOut" => {
                // zeros in place of the conditioning and of its pooled output; what else the
                // conditioning carries (masks, hooks, guides, the frame rate) stays
                match self.input(inp, "conditioning")? {
                    Val::Cond(cs) => {
                        let zeroed: Vec<crate::clip::Cond> = cs
                            .iter()
                            .map(|c| {
                                Ok(crate::clip::Cond { cond: c.cond.zeros_like()?, pooled: c.pooled.zeros_like()?, props: c.props.clone() })
                            })
                            .collect::<Result<_>>()?;
                        vec![Val::Cond(Rc::new(zeroed))]
                    }
                    Val::LtxCond(c) => vec![Val::LtxCond(Rc::new(c.zeroed()?))],
                    _ => bail!("ConditioningZeroOut: this kind of conditioning is not implemented yet"),
                }
            }
            "LatentComposite" => {
                // nodes.py: samples_from pasted into a copy of samples_to at (x // 8, y // 8), cut
                // at its edges; with a feather, blended through a mask whose edge rows and columns
                // (those not on samples_to's border) are scaled step by step, all in f32 as on
                // ComfyUI's CPU latents: from * mask + to * (1 - mask), each product rounded
                let Val::Latent(to_l) = self.input(inp, "samples_to")? else { bail!("LatentComposite: samples_to is not an SDXL latent") };
                let Val::Latent(from) = self.input(inp, "samples_from")? else {
                    bail!("LatentComposite: samples_from is not an SDXL latent")
                };
                let (to, from) = (to_l.z.clone(), from.z);
                let (x, y, feather) = (self.int_arg(inp, "x")? / 8, self.int_arg(inp, "y")? / 8, self.int_arg(inp, "feather")? / 8);
                let (b, c, th, tw) = to.dims4()?;
                let (fb, fc, fh, fw) = from.dims4()?;
                anyhow::ensure!(fc == c && (fb == b || fb == 1), "LatentComposite: a {fb}x{fc} latent into a {b}x{c} one");
                anyhow::ensure!(x < tw && y < th, "LatentComposite: ({x}, {y}) is outside a {tw}x{th} latent");
                let (hc, wc) = (fh.min(th - y), fw.min(tw - x));
                let mut s: Vec<f32> = to.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let fv: Vec<f32> = from.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let mut mask = vec![1f32; hc * wc];
                for t in 0..feather {
                    let f = ((1.0f64 / feather as f64) * (t + 1) as f64) as f32;
                    if y != 0 && t < hc {
                        mask[t * wc..(t + 1) * wc].iter_mut().for_each(|m| *m *= f);
                    }
                    if y + hc < th && t < hc {
                        let r = hc - 1 - t;
                        mask[r * wc..(r + 1) * wc].iter_mut().for_each(|m| *m *= f);
                    }
                    if x != 0 && t < wc {
                        (0..hc).for_each(|r| mask[r * wc + t] *= f);
                    }
                    if x + wc < tw && t < wc {
                        (0..hc).for_each(|r| mask[r * wc + wc - 1 - t] *= f);
                    }
                }
                for i in 0..b {
                    let fi = if fb == 1 { 0 } else { i };
                    for ch in 0..c {
                        for r in 0..hc {
                            for q in 0..wc {
                                let src = fv[((fi * c + ch) * fh + r) * fw + q];
                                let dst = &mut s[((i * c + ch) * th + y + r) * tw + x + q];
                                *dst = if feather == 0 {
                                    src
                                } else {
                                    let m = mask[r * wc + q];
                                    let a = src * m;
                                    let bb = *dst * (1.0f32 - m);
                                    a + bb
                                };
                            }
                        }
                    }
                }
                // samples_to.copy(): its noise mask and batch_index go on
                vec![Val::Latent(to_l.with(Tensor::from_vec(s, (b, c, th, tw), &dev)?))]
            }
            "ImageCompositeMasked" | "LatentCompositeMasked" => {
                // comfy_extras/nodes_mask.py composite(), multiplier 1 for pictures and 8 for SDXL
                // latents: the source (stretched to the destination by F.interpolate bilinear with
                // resize_source) pasted at (x, y) // multiplier through the mask (bilinear to the
                // source's size, or ones), each part's product rounded, then summed, in f32 as on
                // ComfyUI's CPU tensors. The latent node keeps the destination's other keys.
                let latent = class == "LatentCompositeMasked";
                let (dst, src, to_l) = if latent {
                    let d = self.sdxl_latent(inp, "destination", class)?;
                    (d.z.clone(), self.sdxl_latent(inp, "source", class)?.z, Some(d))
                } else {
                    (image(self, "destination")?, image(self, "source")?, None)
                };
                let (x, y) = (self.int_arg(inp, "x")?, self.int_arg(inp, "y")?);
                let resize = self.flag_arg(inp, "resize_source")?;
                let mask = match inp.get("mask") {
                    Some(Value::Array(_)) => match self.input(inp, "mask")? {
                        Val::Mask(m) => Some(m),
                        _ => bail!("{class}: mask is not a mask"),
                    },
                    _ => None,
                };
                let (b, c, h, w) = dst.dims4()?;
                let (_, sc, _, _) = src.dims4()?;
                anyhow::ensure!(c == sc, "{class}: a source of {sc} channels into a destination of {c}");
                anyhow::ensure!(latent || c == 3, "ImageCompositeMasked: pictures with an alpha channel are not implemented yet");
                let out = composite(&dst, &src, x, y, mask.as_ref(), if latent { 8 } else { 1 }, resize)?;
                let out = Tensor::from_vec(out, (b, c, h, w), &dev)?;
                match to_l {
                    Some(l) => vec![Val::Latent(l.with(out))],
                    None => vec![Val::Image(out)],
                }
            }
            "ImagePadForOutpaint" => {
                // nodes.py: the picture on a canvas of 0.5 grown by left, top, right and bottom,
                // and a (1, H, W) mask of ones there with outpaint_mask over the picture itself
                let img = image(self, "image")?;
                let sides =
                    [self.int_arg(inp, "left")?, self.int_arg(inp, "top")?, self.int_arg(inp, "right")?, self.int_arg(inp, "bottom")?];
                let feather = self.int_arg(inp, "feathering")?;
                let [left, top, right, bottom] = sides;
                let (n, c, h, w) = img.dims4()?;
                let (nh, nw) = (h + top + bottom, w + left + right);
                let px: Vec<f32> = img.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let mut out = vec![0.5f32; n * c * nh * nw];
                for plane in 0..n * c {
                    for i in 0..h {
                        let to = (plane * nh + top + i) * nw + left;
                        out[to..to + w].copy_from_slice(&px[(plane * h + i) * w..(plane * h + i + 1) * w]);
                    }
                }
                let inner = outpaint_mask(h, w, sides, feather);
                let mut mask = vec![1f32; nh * nw];
                for i in 0..h {
                    mask[(top + i) * nw + left..(top + i) * nw + left + w].copy_from_slice(&inner[i * w..(i + 1) * w]);
                }
                vec![Val::Image(Tensor::from_vec(out, (n, c, nh, nw), &dev)?), Val::Mask(Tensor::from_vec(mask, (1, nh, nw), &dev)?)]
            }
            "LatentFlip" | "LatentRotate" | "LatentCrop" | "LatentMultiply" => {
                let l = self.sdxl_latent(inp, "samples", class)?;
                let z = l.z.clone();
                let out = match class {
                    // torch.flip over the rows ("x-axis: vertically") or the columns
                    "LatentFlip" => {
                        let method = self.text_arg(inp, "flip_method")?;
                        match method.chars().next() {
                            Some('x') => z.flip(&[2])?,
                            Some('y') => z.flip(&[3])?,
                            _ => z,
                        }
                    }
                    "LatentRotate" => rot90_wh(&z, &self.text_arg(inp, "rotation")?)?,
                    "LatentCrop" => {
                        // samples[:, :, y:y + height // 8, x:x + width // 8], the corner (x // 8,
                        // y // 8) held at least 8 latent pixels from the far edges, the slice cut at
                        // the latent's border as Python cuts it
                        let (_, _, h, w) = z.dims4()?;
                        anyhow::ensure!(h >= 8 && w >= 8, "LatentCrop: a latent under 64x64 pixels is not implemented yet");
                        let (x, y) = ((self.int_arg(inp, "x")? / 8).min(w - 8), (self.int_arg(inp, "y")? / 8).min(h - 8));
                        let (cw, ch) = (self.int_arg(inp, "width")? / 8, self.int_arg(inp, "height")? / 8);
                        let (cw, ch) = (cw.min(w - x), ch.min(h - y));
                        anyhow::ensure!(cw >= 1 && ch >= 1, "LatentCrop: nothing left of the latent");
                        z.narrow(2, y, ch)?.narrow(3, x, cw)?
                    }
                    // s1 * multiplier, the Python float made f32
                    _ => {
                        let k = self.float_arg(inp, "multiplier")? as f32;
                        zip_f32(&z, &z, &dev, |a, _| a * k)?
                    }
                };
                vec![Val::Latent(l.with(out.contiguous()?))]
            }
            "RepeatLatentBatch" => {
                // nodes.py: samples.copy() with the samples repeated `amount` times along the batch;
                // a noise mask of more than one picture is repeated the same way (one picture's
                // stays, and the sampler repeats it to the batch), and a batch_index is extended by
                // its span for each copy, so every copy draws noise of its own
                let l = self.sdxl_latent(inp, "samples", class)?;
                let amount = self.int_arg(inp, "amount")?.max(1);
                let mut out = l.with(l.z.repeat((amount, 1, 1, 1))?);
                if let Some(m) = l.mask.as_ref().filter(|m| m.dim(0).is_ok_and(|b| b > 1)) {
                    out.mask = Some(m.repeat((amount, 1, 1, 1))?);
                }
                if let Some(ix) = &l.index {
                    let span = ix.iter().max().unwrap_or(&0) - ix.iter().min().unwrap_or(&0) + 1;
                    out.index = Some(Rc::new((0..amount as i64).flat_map(|i| ix.iter().map(move |x| x + i * span)).collect()));
                }
                vec![Val::Latent(out)]
            }
            "LatentFromBatch" => {
                // nodes.py: samples.copy() cut to `length` latents from batch_index (counted from
                // the end when negative, held inside the batch); a noise mask of more than one
                // picture repeated to the batch and cut the same way; and the batch_index those
                // latents had, or their places in the batch, so each keeps the noise it had there
                let l = self.sdxl_latent(inp, "samples", class)?;
                let n = l.z.dim(0)? as i64;
                let at = self.arg(inp, "batch_index")?.as_i64().context("LatentFromBatch: batch_index is not a whole number")?;
                let at = (if at < 0 { at + n } else { at }).min(n - 1).max(0) as usize;
                let len = self.int_arg(inp, "length")?.min(n as usize - at);
                let mut out = l.with(l.z.narrow(0, at, len)?.contiguous()?);
                if let Some(m) = &l.mask {
                    let mb = m.dim(0)?;
                    if mb > 1 {
                        let rows: Vec<u32> = (at..at + len).map(|i| (i % mb) as u32).collect();
                        out.mask = Some(m.index_select(&Tensor::new(rows.as_slice(), m.device())?, 0)?);
                    }
                }
                out.index = Some(Rc::new(match &l.index {
                    Some(ix) => ix.iter().skip(at).take(len).copied().collect(),
                    None => (at..at + len).map(|i| i as i64).collect(),
                }));
                vec![Val::Latent(out)]
            }
            "LatentBatch" | "BatchLatentsNode" => {
                // LatentBatch (comfy_extras/nodes_latent.py, deprecated) and Batch Latents, which
                // replaced it (nodes_post_processing.py batch_latents, its inputs latents.latent0,
                // latents.latent1, ...): the first latent's dict with every latent's samples one
                // after another, each brought to the first's size by a bilinear common_upscale with
                // a centre crop (reshape_latent_to), and a batch_index made of each one's own
                // batch_index or its places in its own batch, so every latent keeps its noise
                let names: Vec<String> = if class == "LatentBatch" {
                    vec!["samples1".into(), "samples2".into()]
                } else {
                    let mut k: Vec<(usize, String)> = inp
                        .keys()
                        .filter_map(|k| k.strip_prefix("latents.latent").and_then(|i| i.parse().ok()).map(|i| (i, k.clone())))
                        .collect();
                    k.sort();
                    k.into_iter().map(|(_, k)| k).collect()
                };
                anyhow::ensure!(!names.is_empty(), "{class}: no latents");
                let mut parts = vec![];
                for name in &names {
                    parts.push(self.sdxl_latent(inp, name, class)?);
                }
                let (_, c, h, w) = parts[0].z.dims4()?;
                let (mut zs, mut index) = (vec![], vec![]);
                for p in &parts {
                    let (b, pc, ph, pw) = p.z.dims4()?;
                    anyhow::ensure!(pc == c, "{class}: latents of {c} and {pc} channels");
                    zs.push(if (ph, pw) == (h, w) {
                        p.z.clone()
                    } else {
                        super::util_nodes::latent_upscale(&p.z, w, h, "bilinear", "center")?
                    });
                    match &p.index {
                        Some(ix) => index.extend(ix.iter().copied()),
                        None => index.extend(0..b as i64),
                    }
                }
                let mut out = parts[0].with(Tensor::cat(&zs.iter().collect::<Vec<_>>(), 0)?);
                out.index = Some(Rc::new(index));
                vec![Val::Latent(out)]
            }
            "LatentBatchSeedBehavior" => {
                // comfy_extras/nodes_latent.py: "random" drops the batch_index (one draw for the
                // whole batch again), "fixed" gives every latent the noise of the first one's index
                // (0 without a batch_index: the seed's first draw)
                let l = self.sdxl_latent(inp, "samples", class)?;
                let mut out = l.clone();
                match self.text_arg(inp, "seed_behavior")?.as_str() {
                    "random" => out.index = None,
                    "fixed" => {
                        let first = l.index.as_ref().and_then(|ix| ix.first().copied()).unwrap_or(0);
                        out.index = Some(Rc::new(vec![first; l.z.dim(0)?]));
                    }
                    other => bail!("LatentBatchSeedBehavior: seed_behavior {other:?}"),
                }
                vec![Val::Latent(out)]
            }
            "LatentBlend" | "LatentAdd" | "LatentSubtract" => {
                // samples1's dict with new samples: LatentBlend (nodes.py, its one "normal" mode)
                // s1 * blend_factor + s2 * (1 - blend_factor); LatentAdd and LatentSubtract
                // (comfy_extras/nodes_latent.py) s1 + s2 and s1 - s2. A second latent of another size
                // is first brought to s1's by common_upscale with a centre crop on the CPU, bicubic
                // for LatentBlend and bilinear for the other two (reshape_latent_to), which then
                // repeat it to s1's batch (repeat_to_batch_size)
                let l1 = self.sdxl_latent(inp, "samples1", class)?;
                let (a, b) = (l1.z.clone(), self.sdxl_latent(inp, "samples2", class)?.z);
                let (na, ca, ha, wa) = a.dims4()?;
                let (nb, cb, hb, wb) = b.dims4()?;
                anyhow::ensure!(
                    ca == cb && (class != "LatentBlend" || nb == na),
                    "{class}: latents of shapes {:?} and {:?} are not implemented yet",
                    a.dims(),
                    b.dims()
                );
                let method = if class == "LatentBlend" { "bicubic" } else { "bilinear" };
                let (b, hb, wb) = if (hb, wb) == (ha, wa) {
                    (b, hb, wb)
                } else {
                    (super::util_nodes::latent_upscale(&b, wa, ha, method, "center")?, ha, wa)
                };
                let b = if nb == na {
                    b
                } else {
                    let v: Vec<f32> = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                    Tensor::from_vec(repeat_to_batch(&v, cb * hb * wb, na), (na, cb, hb, wb), &dev)?
                };
                let out = match class {
                    "LatentBlend" => {
                        let f = self.float_arg(inp, "blend_factor")?;
                        let (ka, kb) = (f as f32, (1.0 - f) as f32);
                        zip_f32(&a, &b, &dev, |x, y| x * ka + y * kb)?
                    }
                    "LatentAdd" => zip_f32(&a, &b, &dev, |x, y| x + y)?,
                    _ => zip_f32(&a, &b, &dev, |x, y| x - y)?,
                };
                vec![Val::Latent(l1.with(out))]
            }
            "PrimitiveString" => vec![Val::Str(self.text_arg(inp, "value")?)],
            "PrimitiveInt" => vec![Val::Int(self.arg(inp, "value")?.as_i64().context("PrimitiveInt: value is not a whole number")?)],
            "PrimitiveFloat" => vec![Val::Float(self.float_arg(inp, "value")?)],
            "PrimitiveBoolean" => vec![Val::Bool(self.flag_arg(inp, "value")?)],
            _ => return Ok(None),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::outpaint_mask;

    #[test]
    fn outpaint_mask_follows_comfyui() {
        // ComfyUI 0.39's ImagePadForOutpaint on a 6x8 picture grown on the left and at the
        // bottom, feathering 2: torch.float32 values printed with repr
        let m = outpaint_mask(6, 8, [8, 0, 0, 8], 2);
        assert_eq!(&m[0..3], &[1.0, 0.25, 0.0]);
        assert_eq!(&m[5 * 8..5 * 8 + 3], &[1.0, 0.25, 0.25]);
        assert_eq!(&m[4 * 8 + 2..4 * 8 + 4], &[0.0, 0.0]);
        // a feather that does not fit twice into each side leaves the picture's mask at 0
        assert!(outpaint_mask(6, 8, [8, 8, 8, 8], 3).iter().all(|&v| v == 0.0));
        // thirds are rounded once, from f64, as torch stores a Python float
        let m = outpaint_mask(20, 20, [0, 8, 0, 0], 3);
        assert_eq!(m[20], 0.444_444_45);
        assert_ne!(m[20], (2.0f32 / 3.0) * (2.0 / 3.0));
        assert_eq!(m[20], ((2.0f64 / 3.0) * (2.0 / 3.0)) as f32);
        assert_eq!(m[2 * 20], ((1.0f64 / 3.0) * (1.0 / 3.0)) as f32);
    }
}
