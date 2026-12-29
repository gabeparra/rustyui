//! SDXL execution policy. A request can replace the server defaults without changing its graph.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UnetPolicy {
    #[default]
    Auto,
    Keep,
    Park,
    Pin,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub unet: UnetPolicy,
    pub independent: bool,
    pub phased: bool,
    pub verify_resize: bool,
    pub half_final: bool,
    pub cuda_graph: bool,
    pub checkpoint_cache_mib: u32,
}

impl Options {
    /// Replay changes how the same operations are submitted. Every other
    /// policy change still starts with fresh model and node caches.
    pub(crate) fn same_session(self, next: Self) -> bool {
        Self { cuda_graph: next.cuda_graph, ..self } == next
    }

    pub fn from_args(args: &[String]) -> Result<Self> {
        let has = |flag| args.iter().any(|a| a == flag);
        let mut checkpoint_cache_mib = 0;
        if let Some(i) = args.iter().position(|a| a == "--checkpoint-cache-mib") {
            checkpoint_cache_mib = args
                .get(i + 1)
                .context("--checkpoint-cache-mib requires a size in MiB")?
                .parse()
                .context("--checkpoint-cache-mib requires a nonnegative integer")?;
        }
        ensure!(
            !(has("--keep-unet") && (has("--park-unet") || has("--pin-unet"))),
            "--keep-unet conflicts with --park-unet and --pin-unet"
        );
        Ok(Self {
            unet: if has("--keep-unet") {
                UnetPolicy::Keep
            } else if has("--pin-unet") {
                UnetPolicy::Pin
            } else if has("--park-unet") {
                UnetPolicy::Park
            } else {
                UnetPolicy::Auto
            },
            independent: has("--independent"),
            phased: has("--phased"),
            verify_resize: has("--verify-resize"),
            half_final: has("--half-final"),
            cuda_graph: has("--cuda-graph"),
            checkpoint_cache_mib,
        })
    }

    pub fn request(self, extra: &Value) -> Result<Self> {
        match extra.get("rustyui_sdxl") {
            None => Ok(self),
            Some(v) => {
                ensure!(v.is_object(), "rustyui_sdxl must be an object");
                let requested: Self = serde_json::from_value(v.clone()).context("invalid rustyui_sdxl")?;
                ensure!(
                    requested.checkpoint_cache_mib <= self.checkpoint_cache_mib,
                    "checkpoint_cache_mib exceeds the server's --checkpoint-cache-mib"
                );
                Ok(requested)
            }
        }
    }
}

type Graph = Map<String, Value>;

fn source(v: &Value) -> Option<String> {
    let link = v.as_array()?;
    if link.len() != 2 || link[1].as_u64() != Some(0) {
        return None;
    }
    Some(link[0].as_str().map(str::to_owned).unwrap_or_else(|| link[0].to_string()))
}

pub fn is_text(class: &Value) -> bool {
    matches!(class.as_str(), Some("CLIPTextEncode" | "CLIPTextEncodeSDXL"))
}

pub fn validate_phased(graph: &Graph) -> Result<()> {
    for (id, node) in graph {
        let class = node["class_type"].as_str().unwrap_or_default();
        let allowed = match class {
            "CheckpointLoaderSimple"
            | "LoraLoader"
            | "LoraLoaderModelOnly"
            | "CLIPSetLastLayer"
            | "EmptyLatentImage"
            | "VAEDecode"
            | "VAEDecodeTiled"
            | "SaveImage"
            | "PreviewImage" => true,
            "KSampler" | "KSamplerAdvanced" => source(&node["inputs"]["latent_image"])
                .and_then(|from| graph.get(&from))
                .is_some_and(|n| n["class_type"] == "EmptyLatentImage"),
            _ => is_text(&node["class_type"]),
        };
        ensure!(allowed, "phased SDXL requires single-pass text-to-image graphs (node {id}, {class})");
    }
    Ok(())
}

/// A reduced-precision tensor must never reach another sampler, even through a side branch.
/// Accept only one output and an unshared upscale, optionally followed by one unshared resize.
pub fn final_upscale(graph: &Graph, outputs: &[String]) -> Result<String> {
    ensure!(outputs.len() == 1 && graph[&outputs[0]]["class_type"] == "SaveImage", "half-final needs one SaveImage");
    let unique = |v: &Value| -> Result<String> {
        let id = source(v).filter(|id| graph.contains_key(id)).context("half-final needs an image link")?;
        let uses = graph
            .values()
            .flat_map(|n| n["inputs"].as_object().into_iter().flat_map(Map::values))
            .filter_map(source)
            .filter(|s| *s == id)
            .count();
        ensure!(uses == 1, "half-final cannot share node {id}");
        Ok(id)
    };
    let mut id = unique(&graph[&outputs[0]]["inputs"]["images"])?;
    if graph[&id]["class_type"] == "ImageScale" {
        id = unique(&graph[&id]["inputs"]["image"])?;
    }
    ensure!(graph[&id]["class_type"] == "ImageUpscaleWithModel", "half-final needs a terminal learned upscale");
    Ok(id)
}

/// Keep every fan-out alive through its last scheduled consumer. Nodes omitted from the
/// execution list can still provide cached inputs, so inspect links on the consumer side.
pub fn last_uses(graph: &Graph, order: &[String]) -> HashMap<String, Vec<String>> {
    let mut done: HashMap<String, Vec<String>> = HashMap::new();
    let mut seen = HashSet::new();
    for id in order.iter().rev() {
        let Some(inputs) = graph[id]["inputs"].as_object() else { continue };
        for from in inputs.values().filter_map(source) {
            let class = graph.get(&from).and_then(|n| n["class_type"].as_str());
            if matches!(class, Some("VAEDecode" | "ImageUpscaleWithModel" | "ImageScale")) && seen.insert(from.clone()) {
                done.entry(id.clone()).or_default().push(from);
            }
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_graph_replay_can_change_in_a_warm_session() {
        let settings = Options { checkpoint_cache_mib: 7000, independent: true, ..Options::default() };
        let graph = Options { cuda_graph: true, ..settings };
        assert!(settings.same_session(graph));
        assert!(graph.same_session(settings));
        for other in [
            Options { unet: UnetPolicy::Park, ..graph },
            Options { half_final: true, ..graph },
            Options { phased: true, ..graph },
            Options { verify_resize: true, ..graph },
            Options { independent: false, ..graph },
            Options { checkpoint_cache_mib: 0, ..graph },
        ] {
            assert!(!settings.same_session(other));
            assert!(!other.same_session(settings));
        }
    }

    #[test]
    fn graph_replay_is_opt_in() {
        assert!(!Options::default().cuda_graph);
        assert!(Options::from_args(&["--cuda-graph".into()]).unwrap().cuda_graph);
        let options = Options::default();
        assert!(options.request(&json!({"rustyui_sdxl":{"cuda_graph":true}})).unwrap().cuda_graph);
        assert!(options.request(&json!({"rustyui_sdxl":{"cuda_graph":"yes"}})).is_err());
    }

    #[test]
    fn request_cannot_raise_the_checkpoint_cache_limit() {
        let defaults = Options::default();
        assert_eq!(defaults.checkpoint_cache_mib, 0);
        let options = Options::from_args(&["--cuda-graph".into(), "--checkpoint-cache-mib".into(), "7000".into()]).unwrap();
        assert!(options.cuda_graph);
        assert_eq!(options.checkpoint_cache_mib, 7000);
        let request = json!({"rustyui_sdxl":{"cuda_graph":true,"checkpoint_cache_mib":4096}});
        assert_eq!(options.request(&request).unwrap().checkpoint_cache_mib, 4096);
        assert_eq!(options.request(&json!({"rustyui_sdxl":{}})).unwrap().checkpoint_cache_mib, 0);
        assert_eq!(options.request(&json!({})).unwrap().checkpoint_cache_mib, 7000);
        assert!(defaults.request(&request).is_err());
        assert!(options.request(&json!({"rustyui_sdxl":{"checkpoint_cache_mib":7001}})).is_err());
        assert!(Options::from_args(&["--checkpoint-cache-mib".into()]).is_err());
        assert!(Options::from_args(&["--checkpoint-cache-mib".into(), "-1".into()]).is_err());
    }

    #[test]
    fn request_is_scoped_and_strict() {
        let options = Options::from_args(&["--independent".into(), "--park-unet".into()]).unwrap();
        assert_eq!(options.request(&json!({})).unwrap(), options);
        assert_eq!(options.request(&json!({"rustyui_sdxl":{}})).unwrap(), Options::default());
        assert_eq!(options.request(&json!({"rustyui_sdxl":{"unet":"keep"}})).unwrap().unet, UnetPolicy::Keep);
        for bad in [json!({"half":true}), json!({"unet":"invalid"}), json!({"phased":1}), json!([])] {
            assert!(options.request(&json!({"rustyui_sdxl":bad})).is_err());
        }
        assert!(Options::from_args(&["--park-unet".into(), "--keep-unet".into()]).is_err());
    }

    #[test]
    fn phased_rejects_a_second_sampler() {
        let mut g = json!({"1":{"class_type":"EmptyLatentImage"},"2":{"class_type":"KSampler","inputs":{"latent_image":[1,0]}}});
        validate_phased(g.as_object().unwrap()).unwrap();
        g["3"] = json!({"class_type":"KSampler","inputs":{"latent_image":["2",0]}});
        assert!(validate_phased(g.as_object().unwrap()).is_err());
    }

    #[test]
    fn branch_prevents_half_and_delays_retirement() {
        let mut g = json!({
            "u":{"class_type":"ImageUpscaleWithModel","inputs":{}},
            "s":{"class_type":"ImageScale","inputs":{"image":["u",0]}},
            "o":{"class_type":"SaveImage","inputs":{"images":["s",0]}}
        });
        let out = ["o".into()];
        assert_eq!(final_upscale(g.as_object().unwrap(), &out).unwrap(), "u");
        g["e"] = json!({"class_type":"VAEEncode","inputs":{"pixels":["u",0]}});
        let graph = g.as_object().unwrap();
        assert!(final_upscale(graph, &out).is_err());
        let retire = last_uses(graph, &["s".into(), "o".into(), "e".into()]);
        assert_eq!(retire["e"], ["u"]);
        assert_eq!(retire["o"], ["s"]);
        assert!(!retire.contains_key("s"));
    }
}
