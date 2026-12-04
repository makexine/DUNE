#!/usr/bin/env python3

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dune.global_propagation import GlobalPropagationBuilder


def build_parser():
    parser = argparse.ArgumentParser(
        description="Build an immutable corpus-wide propagated state snapshot without reading gold answers"
    )
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--mode", default="derived")
    parser.add_argument("--round", type=int, choices=[1, 2], required=True)
    parser.add_argument("--writeback-result", action="append", default=[])
    parser.add_argument("--max-conversations", type=int)
    parser.add_argument("--range-start", type=int, default=0)
    parser.add_argument("--range-end", type=int)
    parser.add_argument(
        "--propagation-mode",
        choices=[
            "hlmrf",
            "full",
            "no_depends_on",
            "single_activity",
            "simple_invalidation",
            "proposition_only",
            "causal_bool",
        ],
        default=os.getenv("MEM0_DERIVED_PROPAGATION_MODE", "hlmrf"),
    )
    parser.add_argument(
        "--edge-mode",
        choices=["rules", "hybrid"],
        default=os.getenv("MEM0_DERIVED_EDGE_BUILD_MODE", "rules"),
    )
    parser.add_argument(
        "--edge-scope",
        choices=["sample", "entity"],
        default=os.getenv("MEM0_DERIVED_GLOBAL_EDGE_SCOPE", "sample"),
    )
    parser.add_argument(
        "--cross-sample-max-neighbors",
        type=int,
        default=int(os.getenv("MEM0_DERIVED_GLOBAL_MAX_NEIGHBORS", "2")),
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_EDGE_THRESHOLD", "0.6")),
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_PROP_STRENGTH", "1.0")),
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_PROP_SPEED", os.getenv("MEM0_DERIVED_PROP_LR", "0.18"))),
        help="Deprecated compatibility option; HLMRF inference is solved to convergence.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=int(os.getenv("MEM0_DERIVED_PROP_MAX_ITERS", "200")),
    )
    parser.add_argument(
        "--convergence-eps",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_PROP_CONVERGENCE_EPS", "0.00001")),
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_PROP_DAMPING", "0.15")),
    )
    parser.add_argument(
        "--hop-decay",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_PROP_HOP_DECAY", "0.92")),
    )
    parser.add_argument(
        "--time-decay",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_PROP_TIME_DECAY", "0.03")),
    )
    parser.add_argument(
        "--prior-weight",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_HLMRF_PRIOR_WEIGHT", "1.0")),
    )
    parser.add_argument(
        "--current-prior-weight",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_HLMRF_CURRENT_PRIOR_WEIGHT", "1.0")),
    )
    parser.add_argument(
        "--support-weight",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_HLMRF_SUPPORT_WEIGHT", "1.0")),
    )
    parser.add_argument(
        "--conflict-weight",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_HLMRF_CONFLICT_WEIGHT", "0.8")),
    )
    parser.add_argument(
        "--dependency-weight",
        type=float,
        default=float(
            os.getenv(
                "MEM0_DERIVED_HLMRF_DEPENDENCY_WEIGHT",
                os.getenv("MEM0_DERIVED_HLMRF_CAUSAL_WEIGHT", "12.0"),
            )
        ),
    )
    parser.add_argument(
        "--causal-weight",
        type=float,
        default=None,
        help="Deprecated alias for --dependency-weight.",
    )
    parser.add_argument(
        "--supersede-weight",
        type=float,
        default=float(os.getenv("MEM0_DERIVED_HLMRF_SUPERSEDE_WEIGHT", "8.0")),
    )
    parser.add_argument(
        "--parser-model",
        default=os.getenv("MEM0_DERIVED_PROP_MODEL", "en_core_web_sm"),
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=int(os.getenv("MEM0_DERIVED_PROP_MAX_NODES", "0")),
    )
    return parser


def main():
    args = build_parser().parse_args()
    builder = GlobalPropagationBuilder(
        dataset_key=args.dataset_name,
        output_root=args.output_root,
        mode=args.mode,
        propagation_mode=args.propagation_mode,
        edge_mode=args.edge_mode,
        edge_threshold=args.edge_threshold,
        strength=args.strength,
        speed=args.speed,
        max_iters=args.max_iters,
        convergence_eps=args.convergence_eps,
        damping=args.damping,
        hop_decay=args.hop_decay,
        time_decay=args.time_decay,
        prior_weight=args.prior_weight,
        current_prior_weight=args.current_prior_weight,
        support_weight=args.support_weight,
        conflict_weight=args.conflict_weight,
        dependency_weight=(
            args.causal_weight if args.causal_weight is not None else args.dependency_weight
        ),
        supersede_weight=args.supersede_weight,
        edge_scope=args.edge_scope,
        cross_sample_max_neighbors=args.cross_sample_max_neighbors,
        parser_model=args.parser_model,
        max_nodes=args.max_nodes,
    )
    result = builder.build(
        dataset_path=args.dataset_path,
        round_id=args.round,
        writeback_result_paths=args.writeback_result,
        max_conversations=args.max_conversations,
        range_start=args.range_start,
        range_end=args.range_end,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
