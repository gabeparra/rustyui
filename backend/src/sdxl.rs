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
    pub tuned_esrgan: bool,
    pub tuned_unet: bool,
    pub tuned_vae: bool,
    pub verify_vae: bool,
    pub fused_geglu: bool,
    pub cuda_graph: bool,
    pub checkpoint_cache_mib: u32,
    pub checkpoint_prefetch: u8,
}

impl Options {
    /// Replay and file read-ahead preserve tensor values. Changing either
    /// must not disturb warm model caches or the sampler's schedule.
    pub(crate) fn same_session(self, next: Self) -> bool {
        Self { cuda_graph: next.cuda_graph, checkpoint_prefetch: next.checkpoint_prefetch, ..self } == next
    }

    pub fn from_args(args: &[String]) -> Result<Self> {
        let has = |flag| args.iter().any(|a| a == flag);
        let fused_geglu = has("--fused-geglu");
        ensure!(!fused_geglu || cfg!(feature = "fused-geglu"), "--fused-geglu requires the fused-geglu build feature");
        let mut checkpoint_prefetch = 0;
        if let Some(i) = args.iter().position(|a| a == "--checkpoint-prefetch") {
            checkpoint_prefetch = args
                .get(i + 1)
                .context("--checkpoint-prefetch requires a reader count")?
                .parse::<u8>()
                .context("--checkpoint-prefetch requires an integer from 0 through 8")?;
            ensure!(checkpoint_prefetch <= 8, "--checkpoint-prefetch allows at most 8 readers");
        }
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
            tuned_esrgan: has("--tuned-esrgan"),
            tuned_unet: has("--tuned-unet"),
            tuned_vae: has("--tuned-vae"),
            verify_vae: has("--verify-vae"),
            fused_geglu,
            cuda_graph: has("--cuda-graph"),
            checkpoint_cache_mib,
            checkpoint_prefetch,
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
                ensure!(
                    requested.checkpoint_prefetch <= self.checkpoint_prefetch,
                    "checkpoint_prefetch exceeds the server's --checkpoint-prefetch"
                );
                ensure!(!requested.fused_geglu || cfg!(feature = "fused-geglu"), "fused_geglu requires the fused-geglu build feature");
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

/// Two independent requests can share their ordered conditioning when
/// only the UNet strengths of a literal, single-chain LoRA stack changed.
/// Reject branches, hooks, linked values and unknown nodes. Their text
/// continues to use full graph signatures.
pub(crate) fn conditioning_key(graph: &Graph, ids: &[String]) -> Option<Vec<Value>> {
    let clip = graph.get(ids.first()?)?.get("inputs")?.get("clip")?;
    let mut key = Vec::new();
    for id in ids {
        let node = graph.get(id)?;
        let inputs = node["inputs"].as_object()?;
        if inputs.get("clip")? != clip || inputs.iter().any(|(k, v)| k != "clip" && (v.is_array() || v.is_object())) {
            return None;
        }
        key.push(node.clone());
    }
    let mut link = clip;
    for _ in 0..graph.len() {
        let edge = link.as_array()?;
        if edge.len() != 2 || edge[1].as_u64() != Some(1) {
            return None;
        }
        let node = graph.get(edge[0].as_str()?)?;
        let inp = &node["inputs"];
        match node["class_type"].as_str()? {
            "CheckpointLoaderSimple" => {
                key.push(Value::from(inp["ckpt_name"].as_str()?));
                return Some(key);
            }
            "LoraLoader" => {
                let model = inp["strength_model"].as_f64()?;
                let strength = inp["strength_clip"].as_f64()?;
                link = &inp["clip"];
                if source(&inp["model"])? != link.get(0)?.as_str()? {
                    return None;
                }
                key.push(serde_json::json!([inp["lora_name"].as_str()?, strength, model == 0.0 && strength == 0.0]));
            }
            _ => return None,
        }
    }
    None
}

/// Only the next scheduled sampler can justify evicting an old UNet
/// early. A cached sampler or another output must not drive that choice.
pub(crate) fn next_sampler_model(graph: &Graph, order: &[String]) -> Option<String> {
    let sampler = order.iter().find_map(|id| {
        let node = graph.get(id)?;
        matches!(node["class_type"].as_str(), Some("KSampler" | "KSamplerAdvanced")).then_some(node)
    })?;
    source(&sampler["inputs"]["model"])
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
    fn conditioning_identity_tracks_order_and_every_text_weight() {
        let mut g = json!({
           "1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"base"}},
           "2":{"class_type":"LoraLoader","inputs":{"model":["1",0],"clip":["1",1],"lora_name":"style","strength_model":1.0,"strength_clip":0.6}},
           "3":{"class_type":"CLIPTextEncode","inputs":{"clip":["2",1],"text":"snow"}},
           "4":{"class_type":"CLIPTextEncode","inputs":{"clip":["2",1],"text":"rain"}}
        });
        let key = |v: &Value| conditioning_key(v.as_object().unwrap(), &["4".into(), "3".into()]);
        let first = key(&g);
        assert!(first.is_some());
        g["2"]["inputs"]["strength_model"] = json!(0.25);
        assert_eq!(first, key(&g));
        assert_ne!(first, conditioning_key(g.as_object().unwrap(), &["3".into(), "4".into()]));
        for (id, k, value) in [
            ("2", "strength_clip", json!(0.1)),
            ("2", "lora_name", json!("other")),
            ("1", "ckpt_name", json!("other")),
            ("3", "text", json!("sun")),
        ] {
            let mut other = g.clone();
            other[id]["inputs"][k] = value;
            assert_ne!(first, key(&other));
        }
        g["2"]["inputs"]["strength_model"] = json!(["5", 0]);
        assert!(key(&g).is_none());
        g["2"]["inputs"]["strength_model"] = json!(0.25);
        g["3"]["inputs"]["clip"] = json!(["1", 1]);
        assert!(key(&g).is_none());
    }

    #[test]
    fn retire_weights_only_for_the_next_scheduled_sampler() {
        let graph = json!({
            "1": {"class_type":"KSampler","inputs":{"model":["base",0]}},
            "2": {"class_type":"KSamplerAdvanced","inputs":{"model":[8,0]}},
            "3": {"class_type":"CLIPTextEncode"},
            "4": {"class_type":"KSampler","inputs":{"model":["wrapper",1]}}
        });
        let g = graph.as_object().unwrap();
        assert_eq!(next_sampler_model(g, &["3".into(), "2".into(), "1".into()]).as_deref(), Some("8"));
        assert_eq!(next_sampler_model(g, &["1".into()]).as_deref(), Some("base"));
        assert!(next_sampler_model(g, &["3".into()]).is_none());
        assert!(next_sampler_model(g, &["4".into(), "1".into()]).is_none());
    }

    #[test]
    fn only_replay_and_read_ahead_can_change_in_a_warm_session() {
        let settings = Options { checkpoint_cache_mib: 7000, independent: true, ..Options::default() };
        let graph = Options { cuda_graph: true, checkpoint_prefetch: 4, ..settings };
        assert!(settings.same_session(graph));
        assert!(graph.same_session(settings));
        for other in [
            Options { unet: UnetPolicy::Park, ..graph },
            Options { half_final: true, ..graph },
            Options { tuned_esrgan: true, ..graph },
            Options { tuned_unet: true, ..graph },
            Options { tuned_vae: true, ..graph },
            Options { verify_vae: true, ..graph },
            Options { fused_geglu: true, ..graph },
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
    fn fused_projection_requires_an_explicit_request_and_build() {
        let base = Options::default();
        assert!(!base.fused_geglu);
        assert!(base.request(&json!({"rustyui_sdxl":{"fused_geglu":1}})).is_err());
        let a = Options::from_args(&["--fused-geglu".to_owned()]);
        let b = base.request(&json!({"rustyui_sdxl":{"fused_geglu":true}}));
        if cfg!(feature = "fused-geglu") {
            assert_eq!(a.unwrap(), Options { fused_geglu: true, ..base });
            let enabled = b.unwrap();
            assert!(enabled.fused_geglu);
            assert_eq!(enabled.request(&json!({"rustyui_sdxl":{}})).unwrap(), base);
        } else {
            assert!(a.is_err() && b.is_err());
        }
    }

    #[test]
    fn tuned_plans_are_opt_in_and_independent_of_precision() {
        let options = Options::default();
        assert!(!options.tuned_esrgan && !options.tuned_unet && !options.tuned_vae && !options.verify_vae);
        let d = Options::from_args(&["--tuned-vae".to_owned(), "--verify-vae".to_owned()]).unwrap();
        assert_eq!(d, Options { tuned_vae: true, verify_vae: true, ..options });
        assert_eq!(d, options.request(&json!({"rustyui_sdxl":{"tuned_vae":true,"verify_vae":true}})).unwrap());
        let layout = Options::from_args(&["--tuned-unet".into()]).unwrap();
        assert!(layout.tuned_unet && !layout.tuned_esrgan);
        assert_eq!(options.request(&json!({"rustyui_sdxl":{"tuned_unet":true}})).unwrap(), layout);
        let cli = Options::from_args(&["--tuned-esrgan".into()]).unwrap();
        assert!(cli.tuned_esrgan && !cli.half_final);
        assert_eq!(options.request(&json!({"rustyui_sdxl":{"tuned_esrgan":true}})).unwrap(), cli);
        assert_eq!(cli.request(&json!({"rustyui_sdxl":{}})).unwrap(), options);
        assert!(cli.request(&json!({"rustyui_sdxl":{"tuned_esrgan":1}})).is_err());
    }

    #[test]
    fn prefetch_is_opt_in_and_the_server_bounds_request_parallelism() {
        let parse = |n: &str| Options::from_args(&["--checkpoint-prefetch".into(), n.into()]);
        assert_eq!(parse("0").unwrap(), Options::default());
        assert_eq!(parse("8").unwrap().checkpoint_prefetch, 8);
        for bad in ["-1", "9", "256", "2.5", "abc"] {
            assert!(parse(bad).is_err());
        }
        assert!(Options::from_args(&["--checkpoint-prefetch".into()]).is_err());
        let req = |n| json!({"rustyui_sdxl":{"checkpoint_prefetch":n}});
        let server = parse("4").unwrap();
        assert_eq!(server.request(&json!({})).unwrap(), server);
        assert_eq!(server.request(&json!({"rustyui_sdxl":{}})).unwrap().checkpoint_prefetch, 0);
        assert_eq!(server.request(&req(2)).unwrap().checkpoint_prefetch, 2);
        assert!(server.request(&req(5)).is_err());
        assert!(Options::default().request(&req(1)).is_err());
        assert!(server.request(&json!({"rustyui_sdxl":{"checkpoint_prefetch":true}})).is_err());
        assert!(server.same_session(parse("2").unwrap()));
        assert!(server.same_session(Options::default()));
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
