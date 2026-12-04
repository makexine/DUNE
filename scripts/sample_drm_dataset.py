#!/usr/bin/env python3

import argparse
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Create a deterministic random subset of a DRM dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    source = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError("Input dataset must be a JSON list")
    if args.count <= 0 or args.count > len(source):
        raise ValueError(f"Invalid sample count {args.count} for dataset size {len(source)}")

    selected_indices = sorted(random.Random(args.seed).sample(range(len(source)), args.count))
    sampled = [source[index] for index in selected_indices]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sampled, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sampling_method": "uniform_without_replacement",
        "random_seed": args.seed,
        "source_path": str(args.input.resolve()),
        "source_sha256": sha256_file(args.input),
        "source_count": len(source),
        "sample_count": len(sampled),
        "selected_source_indices": selected_indices,
        "selected_sample_ids": [item.get("sample_id") for item in sampled],
        "output_path": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
