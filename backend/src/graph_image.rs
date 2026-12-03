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
];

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
            "PrimitiveString" => vec![Val::Str(self.text_arg(inp, "value")?)],
            "PrimitiveInt" => vec![Val::Int(self.arg(inp, "value")?.as_i64().context("PrimitiveInt: value is not a whole number")?)],
            "PrimitiveFloat" => vec![Val::Float(self.float_arg(inp, "value")?)],
            "PrimitiveBoolean" => vec![Val::Bool(self.flag_arg(inp, "value")?)],
            _ => return Ok(None),
        }))
    }
}
