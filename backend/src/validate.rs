//! Checks a graph when it arrives, as ComfyUI's validate_prompt does, so that a wrong link, a
//! missing model or a bad number is refused there and then, with the node it is in. The engine
//! reads inputs as it reaches them: without this, a typo in an ImageScale is found only once the
//! picture it would scale has been rendered.
//!
//! The rules are the nodes' own /object_info entries. As in ComfyUI a number may arrive as
//! another kind of number or as text (832.0 or "832" for a width) and is put right in the graph.
//! An input whose kind is not known here (ComfyUI's dynamic combos, a custom node's own widgets)
//! is left for the node to judge, and so is a choice from a list taken from ComfyUI, which the
//! engine may read more widely: a graph the engine can run is never refused.

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Kinds that only ever come from another node.
const LINKED: [&str; 15] = [
    "MODEL",
    "CLIP",
    "VAE",
    "CONDITIONING",
    "LATENT",
    "IMAGE",
    "MASK",
    "UPSCALE_MODEL",
    "CONTROL_NET",
    "GUIDER",
    "NOISE",
    "SAMPLER",
    "SIGMAS",
    "VIDEO",
    "LATENT_UPSCALE_MODEL",
];

/// The nodes whose lists of choices rustyui writes itself: what it runs, no more and no less.
/// Other lists are ComfyUI's or a custom node's.
const OWN_CHOICES: [&str; 4] = ["KSampler", "KSamplerAdvanced", "ImageScale", "ImageScaleToTotalPixels"];

/// The endings of model files, whichever loader names them.
const MODEL_FILES: [&str; 6] = [".safetensors", ".sft", ".ckpt", ".pth", ".pt", ".bin"];

/// The models folders the engine looks in for an input that names a model file.
fn folders(class: &str, input: &str) -> Option<&'static [&'static str]> {
    Some(match (class, input) {
        ("CheckpointLoaderSimple" | "LTXAVTextEncoderLoader" | "LTXVAudioVAELoader", "ckpt_name") => &["checkpoints"],
        ("LoraLoader" | "LoraLoaderModelOnly" | "CreateHookLora" | "CreateHookLoraModelOnly", "lora_name") => &["loras"],
        ("UpscaleModelLoader", "model_name") => &["upscale_models"],
        ("LatentUpscaleModelLoader", "model_name") => &["latent_upscale_models"],
        ("ControlNetLoader", "control_net_name") => &["controlnet"],
        ("UNETLoader", "unet_name") => &["diffusion_models", "unet"],
        ("CLIPLoader", "clip_name") => &["text_encoders", "clip"],
        ("LTXAVTextEncoderLoader", "text_encoder") => &["text_encoders"],
        ("VAELoader", "vae_name") => &["vae"],
        _ => return None,
    })
}

/// A node id as a link gives it: text, or a number from some tools.
fn link_id(id: &Value) -> String {
    id.as_str().map(str::to_owned).unwrap_or_else(|| id.to_string())
}

/// [node, output]. What counts is what the engine follows (Engine::signature, comfy_order and eval):
/// any pair whose second part is a whole number, whatever the first is. A narrower rule here would
/// let a loop through in a shape only the engine reads as a link.
fn as_link(v: &Value) -> Option<(&Value, &Value)> {
    match v.as_array().map(Vec::as_slice) {
        Some([id, out]) if out.is_u64() => Some((id, out)),
        _ => None,
    }
}

/// The nodes a node's inputs link to.
fn links(node: &Value) -> impl Iterator<Item = String> + '_ {
    node["inputs"].as_object().into_iter().flat_map(Map::values).filter_map(as_link).map(|(from, _)| link_id(from))
}

/// The longest chain of nodes a graph may have. The engine recurses along the links in places, at
/// under a KiB a node, and the command line runs it on a main thread's 8 MiB.
const MAX_DEPTH: usize = 5_000;

/// The nodes `outputs` need, themselves included. Walks without recursion: even a large cycle must
/// be refused before the engine starts recursing or loading models.
pub fn dependencies(graph: &Map<String, Value>, outputs: &[String]) -> anyhow::Result<Vec<String>> {
    // the nodes walked, each with the length of the longest chain that ends in it
    let mut done: HashMap<String, usize> = HashMap::new();
    let mut active = HashSet::new();
    let mut stack: Vec<(String, bool)> = outputs.iter().map(|id| (id.clone(), false)).collect();
    while let Some((id, leaving)) = stack.pop() {
        if leaving {
            active.remove(&id);
            let above = links(&graph[&id]).filter_map(|from| done.get(&from)).max().copied().unwrap_or(0);
            anyhow::ensure!(above < MAX_DEPTH, "the chain of nodes up to node {id} is longer than {MAX_DEPTH}");
            done.insert(id, above + 1);
            continue;
        }
        if done.contains_key(&id) {
            continue;
        }
        // a link to no node is the fault of the node holding it, which `inputs` names
        let Some(node) = graph.get(&id) else { continue };
        if !active.insert(id.clone()) {
            anyhow::bail!("cycle in the dependencies of node {id}");
        }
        stack.push((id, true));
        stack.extend(links(node).map(|from| (from, false)));
    }
    let mut ids: Vec<String> = done.into_keys().collect();
    ids.sort();
    Ok(ids)
}

struct Problem {
    kind: &'static str,
    message: String,
}

fn problem(kind: &'static str, message: impl Into<String>) -> Problem {
    Problem { kind, message: message.into() }
}

/// What ComfyUI's int() makes of a value: whole numbers as they are, others cut off, text read.
fn whole(v: &Value) -> Option<i128> {
    match v {
        Value::Number(n) => match (n.as_u64(), n.as_i64()) {
            (Some(u), _) => Some(u as i128),
            (_, Some(i)) => Some(i as i128),
            _ => n.as_f64().map(|f| f.trunc() as i128),
        },
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(*b as i128),
        _ => None,
    }
}

fn float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok().filter(|f: &f64| f.is_finite()),
        Value::Bool(b) => Some(*b as u8 as f64),
        _ => None,
    }
}

fn range(name: &str, got: impl std::fmt::Display, low: bool, high: bool, opts: &Value) -> Result<(), Problem> {
    if low {
        return Err(problem("value_smaller_than_min", format!("{name}: {got} is smaller than the least it can be, {}", opts["min"])));
    }
    if high {
        return Err(problem("value_bigger_than_max", format!("{name}: {got} is bigger than the most it can be, {}", opts["max"])));
    }
    Ok(())
}

/// A value input: checked, and in the kind of value the engine reads.
fn value(class: &str, name: &str, v: &Value, spec: &Value, own: bool, models: &Path) -> Result<Value, Problem> {
    let wrong = |want: &str| problem("invalid_input_type", format!("{name}: {v} is not {want}"));
    if let Some(folders) = folders(class, name) {
        let file = v.as_str().ok_or_else(|| wrong("a file name"))?;
        let low = file.to_lowercase();
        let there = crate::paths::contained(file).is_some_and(|rel| folders.iter().any(|f| models.join(f).join(&rel).is_file()));
        if there && MODEL_FILES.iter().any(|e| low.ends_with(e)) {
            return Ok(v.clone());
        }
        return Err(problem("value_not_in_list", format!("{name}: {file:?} is not in the models folder's {}", folders.join(" or "))));
    }
    let (ty, opts) = (&spec[0], &spec[1]);
    if let Some(choices) = ty.as_array() {
        if !own || choices.contains(v) {
            return Ok(v.clone());
        }
        let known: Vec<String> = choices.iter().map(|c| c.as_str().map(str::to_string).unwrap_or_else(|| c.to_string())).collect();
        return Err(problem("value_not_in_list", format!("{name}: {v} is not one of {}", known.join(", "))));
    }
    match ty.as_str().unwrap_or("") {
        "INT" => {
            let n = whole(v).ok_or_else(|| wrong("a whole number"))?;
            range(name, n, whole(&opts["min"]).is_some_and(|m| n < m), whole(&opts["max"]).is_some_and(|m| n > m), opts)?;
            // as it came when it is one already: the picture's own copy of the graph keeps it
            Ok(if v.is_u64() || v.is_i64() {
                v.clone()
            } else if let Ok(u) = u64::try_from(n) {
                json!(u)
            } else {
                json!(i64::try_from(n).map_err(|_| wrong("a whole number of a size a node takes"))?)
            })
        }
        "FLOAT" => {
            let n = float(v).ok_or_else(|| wrong("a number"))?;
            range(name, n, float(&opts["min"]).is_some_and(|m| n < m), float(&opts["max"]).is_some_and(|m| n > m), opts)?;
            Ok(if v.is_number() { v.clone() } else { json!(n) })
        }
        "STRING" => match v {
            Value::String(_) => Ok(v.clone()),
            Value::Number(_) | Value::Bool(_) => Ok(json!(v.to_string())),
            _ => Err(wrong("text")),
        },
        t if LINKED.contains(&t) => Err(problem("required_input_missing", format!("{name}: has to come from another node"))),
        _ => Ok(v.clone()),
    }
}

/// Whether an input left out is certain to stop the render: what only another node can give, a
/// model file, or a prompt's text. The engine has its own defaults for most others (KSampler's
/// denoise, VAEDecodeTiled's temporal sizes), as tools leave them out.
fn needed(class: &str, name: &str, spec: &Value) -> bool {
    spec[0].as_str().is_some_and(|ty| LINKED.contains(&ty))
        || folders(class, name).is_some()
        || (class == "CLIPTextEncode" && name == "text")
}

/// A link: its node is there, has that output, and gives what the input takes.
fn link(name: &str, (from, out): (&Value, &Value), want: &Value, graph: &Map<String, Value>, specs: &Value) -> Result<(), Problem> {
    let id = link_id(from);
    let bad = |why: String| problem("bad_linked_input", format!("{name}: {why}"));
    let node = graph.get(&id).ok_or_else(|| bad(format!("there is no node {id}")))?;
    let out = out.as_u64().ok_or_else(|| bad(format!("{out} is not the number of an output")))? as usize;
    let Some(outputs) = node["class_type"].as_str().and_then(|c| specs[c]["output"].as_array()) else { return Ok(()) };
    let got = outputs.get(out).ok_or_else(|| bad(format!("node {id} has no output {out}")))?;
    // only the kinds that are never converted: numbers, text and choices are the node's to read
    match (want.as_str(), got.as_str()) {
        (Some(w), Some(g)) if w != g && (LINKED.contains(&w) || LINKED.contains(&g)) && ![w, g].iter().any(|t| t.contains(['*', ','])) => {
            Err(problem("return_type_mismatch", format!("{name}: node {id} gives {g}, and this takes {w}")))
        }
        (None, Some(g)) if LINKED.contains(&g) => {
            Err(problem("return_type_mismatch", format!("{name}: node {id} gives {g}, and this takes a choice from its list")))
        }
        _ => Ok(()),
    }
}

/// Checks (and puts right) the inputs of the nodes `ids` against `specs`, /object_info's entries by
/// class. Answers ComfyUI's node_errors, empty when the graph can run.
pub fn inputs(graph: &mut Map<String, Value>, ids: &[String], specs: &Value, models: &Path) -> Map<String, Value> {
    let mut errors = BTreeMap::new();
    let mut fixed = vec![];
    for id in ids {
        let Some(node) = graph.get(id) else { continue };
        let Some(class) = node["class_type"].as_str() else { continue };
        let own = OWN_CHOICES.contains(&class);
        let mut found = vec![];
        for (section, required) in [("required", true), ("optional", false)] {
            for (name, spec) in specs[class]["input"][section].as_object().into_iter().flatten() {
                // ComfyUI's dynamic inputs go by other names in the graph
                let dynamic = spec[0].as_str().is_some_and(|t| t.starts_with("COMFY_"));
                let checked = match node["inputs"].get(name) {
                    _ if dynamic => Ok(None),
                    None | Some(Value::Null) if required && needed(class, name, spec) => {
                        Err(problem("required_input_missing", format!("{name}: missing")))
                    }
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => match as_link(v) {
                        Some(l) => link(name, l, &spec[0], graph, specs).map(|_| None),
                        None => value(class, name, v, spec, own, models).map(|n| (n != *v).then_some(n)),
                    },
                };
                match checked {
                    Ok(Some(v)) => fixed.push((id.clone(), name.clone(), v)),
                    Ok(None) => {}
                    Err(p) => {
                        found.push(json!({"type": p.kind, "message": p.message, "details": name, "extra_info": {"input_name": name}}))
                    }
                }
            }
        }
        if !found.is_empty() {
            errors.insert(id.clone(), json!({"errors": found, "dependent_outputs": [], "class_type": class}));
        }
    }
    for (id, name, v) in fixed {
        graph[&id]["inputs"][&name] = v;
    }
    errors.into_iter().collect()
}

/// node_errors in words, one line a problem, for whoever shows only the message.
pub fn summary(errors: &Map<String, Value>) -> String {
    let lines = errors.iter().flat_map(|(id, e)| {
        let class = e["class_type"].as_str().unwrap_or("").to_string();
        e["errors"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(move |p| format!("{class} (node {id}): {}", p["message"].as_str().unwrap_or("")))
    });
    lines.collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn needs(graph: Value, outputs: &[&str]) -> anyhow::Result<Vec<String>> {
        dependencies(graph.as_object().unwrap(), &outputs.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn rejects_self_links_and_cycles_including_numeric_links() {
        for link in [json!(["1", 0]), json!([2, 0]), json!([true, 0]), json!([null, 0])] {
            let graph = json!({
                "out": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
                "1": {"inputs": {"a": link}},
                "2": {"inputs": {"a": ["1", 0]}},
                "true": {"inputs": {"any": ["1", 0]}},
                "null": {"inputs": {"any": ["1", 0]}}
            });
            assert!(needs(graph, &["out"]).unwrap_err().to_string().contains("cycle"));
        }
    }

    #[test]
    fn a_chain_is_walked_without_recursion_and_kept_to_a_length_the_engine_can_follow() {
        let chain = |n: usize| {
            let node = |i: usize| if i + 1 < n { json!({"inputs": {"a": [i + 1, 0]}}) } else { json!({"inputs": {}}) };
            (0..n).map(|i| (i.to_string(), node(i))).collect::<Map<_, _>>()
        };
        let out = ["0".to_string()];
        assert_eq!(dependencies(&chain(MAX_DEPTH), &out).unwrap().len(), MAX_DEPTH);
        assert!(dependencies(&chain(MAX_DEPTH + 1), &out).unwrap_err().to_string().contains("longer than"));
        let mut long = chain(200_000);
        assert!(dependencies(&long, &out).is_err());
        long["199999"] = json!({"inputs": {"a": ["0", 0]}});
        assert!(dependencies(&long, &out).unwrap_err().to_string().contains("cycle"));
        // wide is not deep: many nodes sharing a few
        let mut wide: Map<String, Value> = (1..20_000).map(|i| (i.to_string(), json!({"inputs": {"a": ["20000", 0]}}))).collect();
        wide.insert("20000".into(), json!({"inputs": {}}));
        wide.insert("0".into(), json!({"inputs": (1..20_000).map(|i| (format!("i{i}"), json!([i, 0]))).collect::<Map<_, _>>()}));
        assert_eq!(dependencies(&wide, &out).unwrap().len(), 20_001);
    }

    #[test]
    fn only_what_the_outputs_need_counts() {
        let graph = json!({
            "out": {"inputs": {"a": ["1", 0], "b": ["2", 0]}},
            "1": {"inputs": {"x": ["3", 0]}},
            "2": {"inputs": {"x": ["3", 1]}},
            "3": {"inputs": {"gone": ["77", 0]}},
            "unused": {"inputs": {"x": ["unused", 0]}}
        });
        assert_eq!(needs(graph, &["out"]).unwrap(), ["1", "2", "3", "out"]);
    }
}
