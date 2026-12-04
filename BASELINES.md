# Baseline dependencies

This package does not redistribute Mem0, A-MEM, their evaluation harness, their metrics implementation, or other baseline implementations.

For comparison experiments install each baseline from its official project and retain its version/commit in the run metadata:

- Mem0: https://github.com/mem0ai/mem0
- A-MEM: https://github.com/agiresearch/A-mem
- LangMem: https://github.com/langchain-ai/langmem
- LightMem: https://github.com/zjunlp/LightMem
- PowerContext / PowerMem: https://github.com/oceanbase/powercontext

Listing a baseline does not claim its code is included or its original defaults match a particular paper run. Follow the same independent two-round QA1 actual-response writeback protocol and keep model/judge configurations explicit. Do not share DUNE's QA1 answers or graph with a baseline.

Historical baseline results and orchestration scripts remain in the private experimental workspace, outside this upload package.
