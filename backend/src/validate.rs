//! Checks a graph before anything walks it.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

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
        // a link to no node is the engine's to report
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
