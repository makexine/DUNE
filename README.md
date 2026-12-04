# DUNE and DRM-Bench

DUNE maintains derived memories after source evidence changes. This release contains the DUNE method and canonical DRM-Bench data. Baseline implementations and the legacy Mem0-derived evaluation harness are excluded; install baselines from their official projects when reproducing a comparison.

## Code

- `dune/`: the actual experimental graph construction, state solver, incremental G1/G2 maintenance, runtime-label isolation, and retrieval modules. The former internal `src/memzero/` path is renamed; no Mem0 SDK implementation is included. Historical `MEM0_DERIVED_*` environment variable names remain for compatibility; their names do not introduce a Mem0 dependency.
- `dune_core_release/`: a smaller standard-library reference and example, with simplified extraction and illustrative weights.
- `scripts/`: graph building, retrieval, data audits, graph annotation metrics, and graph-error sensitivity.

The production graph modules are copied without algorithm changes. Script imports use the new `dune` namespace. The old generic experiment runner, SDK/storage wrappers, baseline adapters, borrowed metrics, prompts, and historical outputs are not part of this release.

## Offline use

Python 3.10+; the fallback graph backend needs only the standard library:

```bash
python3 -B dune_core_release/example.py
python3 -B scripts/audit_runtime_label_isolation.py dataset/drm_se.json
python3 -B scripts/build_global_propagation_snapshot.py \
  --dataset-name drm_se --dataset-path dataset/drm_se.json \
  --output-root tmp/snapshots --round 1 --max-conversations 1
```

To retrieve, pass the scenario's `sample_id` and a question:

```bash
python3 scripts/retrieve_dune.py --help
```

An optional spaCy dependency parser can be installed with `pip install spacy` and `python -m spacy download en_core_web_sm`. Without it, extraction uses `simple_fallback`. Parser/model versions and backend must be recorded when reporting results; they affect graph construction.

## Two-round protocol

1. Build and solve G1 from Session 1 only.
2. Generate QA1 answers with your answer model using G1 retrieval.
3. Record actual model responses and the proposition IDs they used.
4. Build G2 by appending those responses and Session 2 to G1, then solve the full graph again.
5. Answer QA2 using G2 retrieval, without query-time propagation.

For G2, pass `--round 2 --writeback-result PATH` to the graph-building script using the same snapshot root, dataset name, and sample range as G1. The writeback JSON maps corpus index strings to rows containing `eval_round: 1`, `memory_mode: "derived"`, `question`, `model_response`, and `used_proposition_node_ids`. Do not write gold answers into memory. Referenced proposition IDs must resolve in the graph.

Gold answers and structural annotations in the datasets are for offline evaluation only. `blind_v1` excludes them from runtime graph building and retrieval. Baselines must maintain their own independent QA1 histories.

This release does not include the old API orchestration/metrics harness, third-party baseline implementations, or saved model outputs. It therefore does not, by itself, regenerate the paper's complete result tables. Its graph methods and data are the real project files; the reference example is separately identified.

## Data and attribution

See `dataset/README.md`, `THIRD_PARTY_NOTICES.md`, and `third_party/` for dataset sources and retained upstream licenses. Dataset JSON files are not rewritten. `MANIFEST.json` records hashes; `release_checks/` records fresh offline checks.

This repository retains its existing Apache-2.0 `LICENSE`. Upstream licenses and attribution notices for third-party material are preserved in `THIRD_PARTY_NOTICES.md` and `third_party/`; those materials remain subject to their corresponding upstream terms.
