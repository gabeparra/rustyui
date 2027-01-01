//! Checks a graph before anything walks it.

use serde_json::{Map, Value};
use std::collections::HashSet;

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

/// The nodes `outputs` need, themselves included. Walks without recursion: even a large cycle must
/// be refused before the engine starts recursing or loading models.
pub fn dependencies(graph: &Map<String, Value>, outputs: &[String]) -> anyhow::Result<Vec<String>> {
    let (mut done, mut active) = (HashSet::new(), HashSet::new());
    let mut stack: Vec<(String, bool)> = outputs.iter().map(|id| (id.clone(), false)).collect();
    while let Some((id, leaving)) = stack.pop() {
        if leaving {
            active.remove(&id);
            done.insert(id);
            continue;
        }
        if done.contains(&id) {
            continue;
        }
        // a link to no node is the engine's to report
        let Some(node) = graph.get(&id) else { continue };
        if !active.insert(id.clone()) {
            anyhow::bail!("cycle in the dependencies of node {id}");
        }
        stack.push((id, true));
        for input in node["inputs"].as_object().into_iter().flat_map(Map::values) {
            if let Some((from, _)) = as_link(input) {
                stack.push((link_id(from), false));
            }
        }
    }
    let mut ids: Vec<String> = done.into_iter().collect();
    ids.sort();
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
    fn a_long_chain_is_walked_without_recursion() {
        let mut graph = Map::new();
        for i in 0..200_000 {
            graph.insert(i.to_string(), json!({"inputs": {"a": [(i + 1) % 200_000, 0]}}));
        }
        assert!(dependencies(&graph, &["0".into()]).is_err());
        graph["199999"] = json!({"inputs": {}});
        assert_eq!(dependencies(&graph, &["0".into()]).unwrap().len(), 200_000);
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
