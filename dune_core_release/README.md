# DUNE Core Reference

This directory contains a small, sanitized reference implementation of DUNE.
It presents the method's core logic rather than the full evaluation system.

## What is included

1. Evidence is represented as proposition nodes.
2. The graph uses four dependency types: `supports`, `contradicts`,
   `depends_on`, and `supersedes`.
3. Every node has two propagated values:
   - **validity**: whether the proposition is supported by the evidence;
   - **currentness**: whether the proposition is still active at the present
     state.
4. The retrieval activity of node `i` is `validity_i * currentness_i`.
5. The lifecycle is incremental:
   - build and solve `G1` from Session 1;
   - answer QA1 and write the model's actual response back with provenance;
   - append the QA1 writeback and Session 2 to form `G2`;
   - solve the complete `G2` before QA2 retrieval.

## Propagation

The validity and currentness state variables are initialized to 1 when a node
is created. Validity additionally has an evidence-derived prior supplied by the
extraction adapter; this is distinct from the initial solver state. Currentness
has a prior of 1. The reference solver uses two full-graph stages.

Validity minimizes prior deviation together with these soft constraints:

```text
supports(A, B):     max(0, validity[A] - validity[B])^2
contradicts(A, B):  max(0, validity[A] + validity[B] - 1)^2
```

Currentness then minimizes its prior deviation with:

```text
supersedes(U, O):   max(0, validity[U] + currentness[O] - 1)^2
depends_on(D, P):   max(0, currentness[D] - currentness[P])^2
```

The validity stage uses projected gradient descent with backtracking. The
currentness stage uses coordinate updates and enforces
`currentness[D] <= currentness[P]`. Thus an update
deactivates the matching old source, and conclusions that used that source are
deactivated through their recorded provenance. Historical evidence remains in
the graph; it is not deleted. The included weights are illustrative defaults,
not the tuned settings used in any reported experiment.

## Extraction interfaces

`extract_nodes` is intentionally minimal and maps one record to one node. Its
input carries the validity prior computed by an external extraction adapter. A
complete implementation can replace it with a proposition parser. Dependency
extraction can likewise be implemented by rules, a classifier, or a language
model, as long as it returns `DependencyEdge` objects with the four relation
types above.

## Alignment with the paper

The reference code follows the paper's formal method: four dependency factors,
separate validity and currentness objectives, full-graph propagation, hard
dependency projection, `G1` to `G2` warm starts, and activity-based ranking.
Lexical matching is used only to form retrieval candidates before activity
ranking. The package omits the production extraction heuristics and the tuned
experimental weights.

## Run the example

```bash
python3 dune_core_release/example.py
```

The example builds `G1`, writes back the QA1 answer, extends the graph to `G2`,
and shows that a Session 2 update lowers both the old source's currentness and
the currentness of the earlier answer that depended on it.

## Intentionally omitted

- API clients, credentials, endpoints, and model-provider settings;
- private datasets, prompts, experiment outputs, and run identifiers;
- storage adapters, batch scheduling, retry logic, and compatibility code;
- production heuristics and tuned experimental parameters.
