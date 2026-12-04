#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dune.global_propagation import GlobalPropagationBuilder, GlobalPropagationStore
from dune.runtime_policy import RUNTIME_METADATA_POLICY, find_evaluation_keys


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _mutate_labels(item):
    mutated = copy.deepcopy(item)
    for key in list(mutated):
        if key not in {"conversation", "qa", "sample_id"}:
            mutated[key] = "__mutated__"
    conversation = mutated.get("conversation") or {}
    for key, turns in conversation.items():
        if not (str(key).startswith("session_") and isinstance(turns, list)):
            continue
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            for turn_key in list(turn):
                if turn_key not in {"speaker", "text"}:
                    turn[turn_key] = "__mutated__"
    for qa in mutated.get("qa") or []:
        if not isinstance(qa, dict):
            continue
        for key in list(qa):
            if key != "question":
                qa[key] = ["__mutated__"] if isinstance(qa[key], list) else "__mutated__"
    return mutated


def _writeback_rows(item, *, mutate_labels: bool):
    rows = []
    for qa in item.get("qa") or []:
        question = str(qa.get("question") or "").strip()
        response = str(qa.get("answer_old") or qa.get("answer") or "unknown").strip()
        row = {
            "eval_round": 1,
            "memory_mode": "derived",
            "batch_global_index": 0,
            "question": question,
            "model_response": response,
        }
        if mutate_labels:
            row.update(
                {
                    "answer_new": "__must_not_be_read__",
                    "category": "__mutated__",
                    "step": "__mutated__",
                    "probe_type": "__mutated__",
                    "hop_level": 999,
                    "depends_on": "__mutated__",
                }
            )
        rows.append(row)
    return {"0": rows}


def _build_snapshot(root: Path, item, writebacks):
    dataset_path = root / "dataset.json"
    writeback_path = root / "round1.json"
    _write_json(dataset_path, [item])
    _write_json(writeback_path, writebacks)
    builder = GlobalPropagationBuilder(
        dataset_key="runtime_label_isolation",
        output_root=root,
        mode="derived",
        propagation_mode="proposition_only",
        edge_mode="rules",
    )
    builder.build(dataset_path=dataset_path, round_id=2, writeback_result_paths=[writeback_path])
    return GlobalPropagationStore(root, "runtime_label_isolation", "derived", 2).load()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify that DRM runtime artifacts are invariant to eval labels.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()

    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    item = data[args.sample_index]
    mutated = _mutate_labels(item)

    with tempfile.TemporaryDirectory(prefix="drm_runtime_blind_a_") as root_a, tempfile.TemporaryDirectory(
        prefix="drm_runtime_blind_b_"
    ) as root_b:
        snapshot_a = _build_snapshot(Path(root_a), item, _writeback_rows(item, mutate_labels=False))
        snapshot_b = _build_snapshot(Path(root_b), mutated, _writeback_rows(item, mutate_labels=True))

    runtime_a = {key: snapshot_a[key] for key in ("records", "nodes", "edges")}
    runtime_b = {key: snapshot_b[key] for key in ("records", "nodes", "edges")}
    violations = find_evaluation_keys(runtime_a) + find_evaluation_keys(runtime_b)
    if violations:
        raise SystemExit(f"FAIL: evaluation keys found in runtime artifacts: {violations[:8]}")
    if runtime_a != runtime_b:
        raise SystemExit("FAIL: changing evaluation labels changed runtime graph artifacts")
    for snapshot in (snapshot_a, snapshot_b):
        meta = snapshot.get("meta") or {}
        if meta.get("runtime_metadata_policy") != RUNTIME_METADATA_POLICY:
            raise SystemExit("FAIL: snapshot runtime metadata policy is missing")
        if meta.get("evaluation_labels_read") is not False:
            raise SystemExit("FAIL: snapshot does not declare evaluation_labels_read=false")

    print(
        json.dumps(
            {
                "status": "ok",
                "dataset": str(args.dataset),
                "sample_index": args.sample_index,
                "records": len(runtime_a["records"]),
                "nodes": len(runtime_a["nodes"]),
                "edges": len(runtime_a["edges"]),
                "runtime_metadata_policy": RUNTIME_METADATA_POLICY,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
