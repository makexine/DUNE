# Upstream data attribution

## EPBench narrative source

Alexis Huet, Zied Ben Houidi, and Dario Rossi. *Episodic Memories Generation and Evaluation Benchmark for Large Language Models* (2025). https://arxiv.org/abs/2501.13121

- Official repository: https://github.com/ahstat/episodic-memory-benchmark — MIT license, preserved in `third_party/EPBench_MIT_LICENSE.txt`.
- Official data release: https://doi.org/10.6084/m9.figshare.28244480.v1 — CC0 1.0 Universal, https://creativecommons.org/publicdomain/zero/1.0/.
- Versioned rights metadata: https://api.datacite.org/dois/10.6084/m9.figshare.28244480.v1, retained in `third_party/EPBench_DATA_CC0_DOI_METADATA.json`.

DRM-EP reuses narrative material/structure and adds DRM-specific sessions, updates and QA annotations. The data rights are established from the official data release, not inferred from the repository's code license. See `third_party/EP_LICENSE_RESEARCH.md` for local-source matching evidence and limitations. No EPBench implementation code or raw source books are bundled.

## ToolBench source

DRM-Tool was developed from ToolBench requests, tool schemas, and execution traces. Upstream: https://github.com/OpenBMB/ToolBench. The bundled upstream README describes its dataset as Apache-2.0. Its license is retained in `third_party/ToolBench-APACHE-2.0.txt`. This notice does not apply that license to unrelated project files.

## Baselines are not redistributed

Mem0, A-MEM, and other comparison systems are used as external baselines. Their implementation code, the old Mem0-derived evaluation harness, and the borrowed A-MEM metrics file have been excluded. References to official baseline projects are in `BASELINES.md`; these references do not redistribute their source.

## Original contributions

No author license for the original DUNE code or DRM-specific additions was chosen automatically. Upstream MIT/CC0/Apache notices cover the respective upstream material only. Code authors can select an appropriate license separately.
