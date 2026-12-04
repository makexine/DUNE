#!/usr/bin/env python3
"""Offline graph-error sensitivity analysis over an immutable propagation snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dune.state_graph import run_hlmrf_inference


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stable_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def perturb_edges(nodes: list[dict], edges: list[dict], rate: float, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    deps = [edge for edge in edges if edge.get("relation_type") == "depends_on"]
    node_ids = [str(node.get("node_id")) for node in nodes if node.get("node_id")]
    requested = round(len(deps) * rate)
    delete_n = min(requested, len(deps))
    deleted = set(id(edge) for edge in rng.sample(deps, delete_n)) if delete_n else set()
    retained = [dict(edge) for edge in edges if id(edge) not in deleted]

    existing = {(str(edge.get("src_node_id")), str(edge.get("dst_node_id"))) for edge in edges}
    candidates = [(src, dst) for src in node_ids for dst in node_ids if src != dst and (src, dst) not in existing]
    add_n = min(requested, len(candidates))
    added_pairs = rng.sample(candidates, add_n) if add_n else []
    for index, (src, dst) in enumerate(added_pairs):
        retained.append({
            "edge_id": f"perturbed_{seed}_{index}",
            "src_node_id": src,
            "dst_node_id": dst,
            "relation_type": "depends_on",
            "confidence": 0.6,
            "direction": "directed",
            "source": "synthetic_graph_error",
        })
    return retained, {
        "original_dependency_edges": len(deps),
        "deleted_correct_dependency_edges": delete_n,
        "inserted_incorrect_dependency_edges": add_n,
        "resulting_dependency_edges": sum(edge.get("relation_type") == "depends_on" for edge in retained),
    }


def node_state_map(nodes: list[dict]) -> dict[str, tuple[float, float]]:
    return {
        str(node["node_id"]): (
            float(node.get("state_truth_prob", node.get("state_prob_active", 0.5))),
            float(node.get("state_current_prob", 1.0)),
        )
        for node in nodes if node.get("node_id")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Snapshot directory containing nodes.jsonl and edges.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rates", default="0,0.1,0.25,0.5")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument("--convergence-eps", type=float, default=1e-5)
    args = parser.parse_args()

    nodes = read_jsonl(args.snapshot / "nodes.jsonl")
    edges = read_jsonl(args.snapshot / "edges.jsonl")
    rates = [float(value) for value in args.rates.split(",") if value.strip()]
    baseline = run_hlmrf_inference({"nodes": nodes, "edges": edges}, max_iters=args.max_iters, convergence_eps=args.convergence_eps)
    baseline_states = node_state_map(baseline["nodes"])
    rows = []

    for rate in rates:
        for repeat in range(args.seeds):
            seed = stable_seed(202610, f"{rate}:{repeat}")
            perturbed, counts = perturb_edges(nodes, edges, rate, seed)
            result = run_hlmrf_inference({"nodes": nodes, "edges": perturbed}, max_iters=args.max_iters, convergence_eps=args.convergence_eps)
            states = node_state_map(result["nodes"])
            shared = sorted(set(baseline_states) & set(states))
            truth_delta = [abs(states[key][0] - baseline_states[key][0]) for key in shared]
            current_delta = [abs(states[key][1] - baseline_states[key][1]) for key in shared]
            objective_breakdown = result.get("trace", {}).get("objective_final_breakdown", {})
            baseline_breakdown = baseline.get("trace", {}).get("objective_final_breakdown", {})
            rows.append({
                "error_rate": rate,
                "repeat": repeat,
                "seed": seed,
                **counts,
                "changed_truth_nodes": sum((states[key][0] >= 0.5) != (baseline_states[key][0] >= 0.5) for key in shared),
                "changed_currentness_nodes": sum((states[key][1] >= 0.5) != (baseline_states[key][1] >= 0.5) for key in shared),
                "mean_abs_truth_probability_delta": sum(truth_delta) / max(1, len(truth_delta)),
                "mean_abs_currentness_probability_delta": sum(current_delta) / max(1, len(current_delta)),
                "objective_final": result.get("trace", {}).get("objective_final"),
                "objective_final_breakdown": objective_breakdown,
                "dependency_loss_delta": objective_breakdown.get("depends_on", 0.0) - baseline_breakdown.get("depends_on", 0.0),
                "propagation_iterations": result.get("trace", {}).get("iterations"),
                "propagation_converged": result.get("trace", {}).get("converged"),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "graph_error_sensitivity",
        "snapshot_path": str(args.snapshot.resolve()),
        "snapshot_id": json.loads((args.snapshot / "meta.json").read_text()).get("snapshot_id"),
        "gold_fields_read": False,
        "evaluation_labels_read": False,
        "runtime_metadata_policy": "blind_v1",
        "baseline_nodes": len(nodes),
        "baseline_edges": len(edges),
        "baseline_dependency_edges": sum(edge.get("relation_type") == "depends_on" for edge in edges),
        "range_start": json.loads((args.snapshot / "meta.json").read_text()).get("range_start"),
        "range_end": json.loads((args.snapshot / "meta.json").read_text()).get("range_end"),
        "samples": json.loads((args.snapshot / "meta.json").read_text()).get("samples"),
        "baseline_trace": baseline.get("trace"),
        "rates": rates,
        "repeats_per_rate": args.seeds,
        "results": rows,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("experiment", "snapshot_id", "baseline_nodes", "baseline_edges", "baseline_dependency_edges", "rates", "repeats_per_rate")}, indent=2))
    print(f"saved={args.output.resolve()}")


if __name__ == "__main__":
    main()
