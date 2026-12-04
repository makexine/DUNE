# DRM-Bench canonical snapshot

| File | Scenarios | QA entries per round |
|---|---:|---:|
| `drm_se.json` | 2,400 | 4,800 |
| `drm_ep.json` | 400 | 800 |
| `drm_tool.json` | 400 | 800 |

All three files are byte-identical copies of the local canonical datasets, totaling 3,200 scenarios and 6,400 questions per round. No old/new answers, annotations, or text have been rewritten for release. See `../MANIFEST.json` for SHA-256 values.

## Format and protocol

Each file is a JSON array. Each item includes `sample_id`, a `conversation` with Session 1 and Session 2 turns/dates, and `qa` with source/derived questions and old/new answers. Track-specific fields record provenance, reasoning/dependency annotations, and tool call sequences. Each QA is evaluated before and after the update. No new train/test split is assigned by this package.

Gold answers, probe types, categories, dependency labels, hop depth, and reasoning annotations are evaluation-only fields, not runtime inputs. Runtime graph building uses visible conversation text, timestamps, the current question and the model's own actual QA1 responses. See `scripts/audit_runtime_label_isolation.py`.

## Provenance and attribution

### Semantic memory

The current SE origin label is `drm_diverse_v3_indirect`. Prior QA/NLI/legal/revision datasets informed scenario and question design. Historical source-bearing variants and raw external corpora are not bundled. Existing inspiration labels remain in the canonical JSON.

### Episodic memory

DRM-EP adapts narrative material and structure from **Episodic Memories Generation and Evaluation Benchmark for Large Language Models**, Alexis Huet, Zied Ben Houidi, and Dario Rossi (2025), https://arxiv.org/abs/2501.13121.

Official code: https://github.com/ahstat/episodic-memory-benchmark (MIT).
Official versioned data: https://doi.org/10.6084/m9.figshare.28244480.v1 (CC0 1.0 Universal, as recorded in the official DOI metadata).

DRM-EP adds two-session correction scenarios, source/derived questions, and dependency mappings; it is a derived DRM-Bench dataset, not the unchanged upstream benchmark. The official data release's CC0 dedication permits reuse and adaptation without requesting individual permission. This package retains source attribution and the CC0 URL as research provenance. CC0 does not relicense our unrelated original code. Raw upstream books are not included.

The source-license investigation and pinned source details are recorded in `../third_party/EP_LICENSE_RESEARCH.md`. Official license/metadata copies are retained in `../third_party/`.

### Procedural memory

DRM-Tool adapts ToolBench requests, API schemas, and tool traces with procedural updates. Upstream: https://github.com/OpenBMB/ToolBench. Its bundled license is preserved at `../third_party/ToolBench-APACHE-2.0.txt`. The historical standalone tool-function sidecar is excluded because its correspondence to this snapshot was not validated.

## Fresh audits

SE and Tool pass the configured zero exact-string new-answer exposure threshold in Session 2. SE also passes the nonliteral-source and derived-hop checks. EP exposes the updated source explicitly in Session 2 (400/400 source questions), while none of its 400 derived answers appears there as an exact string. Applying SE's all-answers zero-exposure threshold to EP therefore produces a recorded warning/failure; this does not silently change EP's direct-source-update design. Exact-string checks do not establish semantic correctness.

The runtime-label isolation check passes for one selected sample per track; it is not exhaustive all-scenario verification. No paid model evaluations were performed during release preparation.
