//! Nodes that move, combine or show pictures, and the primitive value nodes, each as ComfyUI
//! defines it: ImageInvert, ImageBatch, EmptyImage, PreviewImage and ConditioningZeroOut
//! (nodes.py), ImageCrop, RepeatImageBatch, ImageFlip and ImageRotate
//! (comfy_extras/nodes_images.py), PrimitiveString, PrimitiveInt, PrimitiveFloat and
//! PrimitiveBoolean (comfy_extras/nodes_primitive.py).
//!
//! ComfyUI holds an IMAGE as f32 on the CPU, (N, H, W, C). Here it is (N, C, H, W) on the card;
//! what these nodes compute is the same f32 arithmetic either way, or no arithmetic at all.

use super::*;

/// The nodes this file runs
pub const IMAGE_NODES: &[&str] = &[
    "ImageInvert",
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
];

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
                let out = if rotation.starts_with("90") {
                    img.flip(&[2])?.transpose(2, 3)?
                } else if rotation.starts_with("180") {
                    img.flip(&[2, 3])?
                } else if rotation.starts_with("270") {
                    img.flip(&[3])?.transpose(2, 3)?
                } else {
                    img
                };
                vec![Val::Image(out.contiguous()?)]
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
                let (to, to_mask) = match self.input(inp, "samples_to")? {
                    Val::Latent(z) => (z, None),
                    Val::MaskedLatent(z, m) => (z, Some(m)),
                    _ => bail!("LatentComposite: samples_to is not an SDXL latent"),
                };
                let from = match self.input(inp, "samples_from")? {
                    Val::Latent(z) | Val::MaskedLatent(z, _) => z,
                    _ => bail!("LatentComposite: samples_from is not an SDXL latent"),
                };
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
                let out = Tensor::from_vec(s, (b, c, th, tw), &dev)?;
                vec![match to_mask {
                    Some(m) => Val::MaskedLatent(out, m),
                    None => Val::Latent(out),
                }]
            }
            "ImageCompositeMasked" => {
                // comfy_extras/nodes_mask.py composite() with multiplier 1: the source (stretched
                // to the destination by F.interpolate bilinear with resize_source) pasted at (x, y)
                // through the mask (bilinear to the source's size, or ones), each part's product
                // rounded, then summed, in f32 as on ComfyUI's CPU pictures
                let dst = image(self, "destination")?;
                let src = image(self, "source")?;
                let (x, y) = (self.int_arg(inp, "x")?, self.int_arg(inp, "y")?);
                let resize = self.flag_arg(inp, "resize_source")?;
                let mask = match inp.get("mask") {
                    Some(Value::Array(_)) => match self.input(inp, "mask")? {
                        Val::Mask(m) => Some(m),
                        _ => bail!("ImageCompositeMasked: mask is not a mask"),
                    },
                    _ => None,
                };
                let (b, dc, h, w) = dst.dims4()?;
                let (sb, sc, sh0, sw0) = src.dims4()?;
                anyhow::ensure!(dc == 3 && sc == 3, "ImageCompositeMasked: pictures with an alpha channel are not implemented yet");
                let mut d: Vec<f32> = dst.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let mut sv: Vec<f32> = src.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let (mut sh, mut sw) = (sh0, sw0);
                if resize {
                    let mut out = Vec::with_capacity(sb * 3 * h * w);
                    for i in 0..sb {
                        out.extend(bilinear_planes(&sv[i * 3 * sh * sw..(i + 1) * 3 * sh * sw], 3, sh, sw, h, w));
                    }
                    (sv, sh, sw) = (out, h, w);
                }
                let sv = repeat_to_batch(&sv, 3 * sh * sw, b);
                let (x, y) = (x.min(w), y.min(h));
                let mv: Vec<f32> = match &mask {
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
                    for ch in 0..3 {
                        for r in 0..vh {
                            for q in 0..vw {
                                let m = mv[(i * sh + r) * sw + q];
                                let a = m * sv[((i * 3 + ch) * sh + r) * sw + q];
                                let p = &mut d[((i * 3 + ch) * h + y + r) * w + x + q];
                                let bb = (1.0f32 - m) * *p;
                                *p = a + bb;
                            }
                        }
                    }
                }
                vec![Val::Image(Tensor::from_vec(d, (b, 3, h, w), &dev)?)]
            }
            "PrimitiveString" => vec![Val::Str(self.text_arg(inp, "value")?)],
            "PrimitiveInt" => vec![Val::Int(self.arg(inp, "value")?.as_i64().context("PrimitiveInt: value is not a whole number")?)],
            "PrimitiveFloat" => vec![Val::Float(self.float_arg(inp, "value")?)],
            "PrimitiveBoolean" => vec![Val::Bool(self.flag_arg(inp, "value")?)],
            _ => return Ok(None),
        }))
    }
}
