#!/usr/bin/env python3
"""Retrieve from a precomputed DUNE graph without a baseline package or API call."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dune.global_propagation import GlobalPropagationRetriever, GlobalPropagationStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot-root', type=Path, required=True)
    parser.add_argument('--dataset-name', required=True)
    parser.add_argument('--round', type=int, choices=(1, 2), required=True)
    parser.add_argument('--sample-id', required=True)
    parser.add_argument('--question', required=True)
    parser.add_argument('--top-k', type=int, default=10)
    args = parser.parse_args()
    store = GlobalPropagationStore(args.snapshot_root, args.dataset_name, 'derived', args.round)
    retriever = GlobalPropagationRetriever.from_store(store)
    result = retriever.retrieve(sample_id=args.sample_id, question=args.question,
                                top_k_memories=args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
