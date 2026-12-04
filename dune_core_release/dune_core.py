"""Minimal, self-contained reference implementation of DUNE.

This module intentionally excludes model calls, storage adapters, dataset code,
and experiment infrastructure.  Proposition and dependency extraction are
represented by small interfaces so a user can connect their preferred parser.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


class Relation(str, Enum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    DEPENDS_ON = "depends_on"
    SUPERSEDES = "supersedes"


@dataclass
class EvidenceRecord:
    """One evidence item before proposition extraction."""

    record_id: str
    text: str
    effective_time: int
    source_type: str = "observation"
    validity_prior: float = 1.0


@dataclass
class EvidenceNode:
    """A proposition node and its propagated state."""

    node_id: str
    text: str
    effective_time: int
    source_type: str
    validity_prior: float = 1.0
    currentness_prior: float = 1.0
    validity: float = 1.0
    currentness: float = 1.0

    @property
    def activity(self) -> float:
        return self.validity * self.currentness


@dataclass(frozen=True)
class DependencyEdge:
    """A typed dependency between two proposition nodes."""

    source: str
    target: str
    relation: Relation


@dataclass
class EvidenceGraph:
    nodes: dict[str, EvidenceNode] = field(default_factory=dict)
    edges: list[DependencyEdge] = field(default_factory=list)

    def clone(self) -> "EvidenceGraph":
        return copy.deepcopy(self)

    def add_node(self, node: EvidenceNode) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"duplicate node id: {node.node_id}")
        self.nodes[node.node_id] = node

    def add_edge(self, edge: DependencyEdge) -> None:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise ValueError(f"edge references an unknown node: {edge}")
        if edge.source == edge.target:
            raise ValueError("self-dependencies are not supported")
        if edge not in self.edges:
            self.edges.append(edge)


@dataclass(frozen=True)
class SolverConfig:
    prior_weight: float = 1.0
    currentness_prior_weight: float = 1.0
    supports_weight: float = 1.0
    contradicts_weight: float = 1.0
    depends_on_weight: float = 1.0
    supersedes_weight: float = 2.0
    max_iterations: int = 300
    tolerance: float = 1e-6


class DUNESolver:
    """Runs two full-graph propagation stages.

    Validity is solved from priors, supports, and contradictions. Currentness
    is then solved from validity, supersession, and provenance dependencies.
    Both stages optimize over every node in the graph.
    """

    def __init__(self, config: SolverConfig | None = None) -> None:
        self.config = config or SolverConfig()

    def solve(self, graph: EvidenceGraph) -> EvidenceGraph:
        """Solve from the graph's current state, enabling a G1-to-G2 warm start."""

        solved = graph.clone()
        self._solve_validity(solved)
        self._solve_currentness(solved)
        return solved

    def _solve_validity(self, graph: EvidenceGraph) -> None:
        config = self.config
        node_ids = list(graph.nodes)
        values = {node_id: _clip(graph.nodes[node_id].validity) for node_id in node_ids}
        incident_weight = {node_id: config.prior_weight for node_id in node_ids}
        for edge in graph.edges:
            if edge.relation == Relation.SUPPORTS:
                relation_weight = config.supports_weight
            elif edge.relation == Relation.CONTRADICTS:
                relation_weight = config.contradicts_weight
            else:
                continue
            incident_weight[edge.source] += 2.0 * relation_weight
            incident_weight[edge.target] += 2.0 * relation_weight
        step_size = 0.95 / max(max(incident_weight.values(), default=1.0), 1e-8)

        def objective(candidate: dict[str, float]) -> float:
            total = 0.5 * config.prior_weight * sum(
                (candidate[node_id] - graph.nodes[node_id].validity_prior) ** 2
                for node_id in node_ids
            )
            for dependency in graph.edges:
                if dependency.relation == Relation.SUPPORTS:
                    violation = max(
                        0.0,
                        candidate[dependency.source] - candidate[dependency.target],
                    )
                    total += 0.5 * config.supports_weight * violation**2
                elif dependency.relation == Relation.CONTRADICTS:
                    violation = max(
                        0.0,
                        candidate[dependency.source]
                        + candidate[dependency.target]
                        - 1.0,
                    )
                    total += 0.5 * config.contradicts_weight * violation**2
            return total

        for _ in range(config.max_iterations):
            current_objective = objective(values)
            gradient = {
                node_id: config.prior_weight
                * (values[node_id] - graph.nodes[node_id].validity_prior)
                for node_id in node_ids
            }
            for edge in graph.edges:
                source = edge.source
                target = edge.target
                if edge.relation == Relation.SUPPORTS:
                    violation = values[source] - values[target]
                    if violation > 0.0:
                        delta = config.supports_weight * violation
                        gradient[source] += delta
                        gradient[target] -= delta
                elif edge.relation == Relation.CONTRADICTS:
                    violation = values[source] + values[target] - 1.0
                    if violation > 0.0:
                        delta = config.contradicts_weight * violation
                        gradient[source] += delta
                        gradient[target] += delta

            trial_step = step_size
            for _ in range(20):
                next_values = {
                    node_id: _clip(values[node_id] - trial_step * gradient[node_id])
                    for node_id in node_ids
                }
                if objective(next_values) <= current_objective + 1e-12:
                    break
                trial_step *= 0.5
            residual = max(
                (abs(next_values[node_id] - values[node_id]) for node_id in node_ids),
                default=0.0,
            )
            values = next_values
            step_size = trial_step
            if residual <= config.tolerance:
                break

        for node_id, value in values.items():
            graph.nodes[node_id].validity = value

    def _solve_currentness(self, graph: EvidenceGraph) -> None:
        config = self.config
        node_ids = list(graph.nodes)
        values = {
            node_id: _clip(graph.nodes[node_id].currentness) for node_id in node_ids
        }
        superseding: dict[str, list[str]] = {
            node_id: [] for node_id in node_ids
        }
        premises: dict[str, list[str]] = {
            node_id: [] for node_id in node_ids
        }
        for edge in graph.edges:
            if edge.relation == Relation.SUPERSEDES:
                superseding[edge.target].append(edge.source)
            elif edge.relation == Relation.DEPENDS_ON:
                premises[edge.source].append(edge.target)

        for _ in range(config.max_iterations):
            residual = 0.0
            for node_id in node_ids:
                old_value = values[node_id]

                def derivative(candidate: float) -> float:
                    total = config.currentness_prior_weight * (
                        candidate - graph.nodes[node_id].currentness_prior
                    )
                    for update_id in superseding[node_id]:
                        violation = graph.nodes[update_id].validity + candidate - 1.0
                        if violation > 0.0:
                            total += config.supersedes_weight * violation
                    for premise_id in premises[node_id]:
                        violation = candidate - values[premise_id]
                        if violation > 0.0:
                            total += config.depends_on_weight * violation
                    return total

                if derivative(0.0) >= 0.0:
                    new_value = 0.0
                elif derivative(1.0) <= 0.0:
                    new_value = 1.0
                else:
                    low, high = 0.0, 1.0
                    for _ in range(64):
                        midpoint = (low + high) / 2.0
                        if derivative(midpoint) > 0.0:
                            high = midpoint
                        else:
                            low = midpoint
                        if high - low <= config.tolerance:
                            break
                    new_value = (low + high) / 2.0

                if premises[node_id]:
                    new_value = min(
                        new_value,
                        min(values[premise_id] for premise_id in premises[node_id]),
                    )
                values[node_id] = _clip(new_value)
                residual = max(residual, abs(values[node_id] - old_value))
            if residual <= config.tolerance:
                break

        for node_id, value in values.items():
            graph.nodes[node_id].currentness = value


def extract_nodes(records: Iterable[EvidenceRecord]) -> list[EvidenceNode]:
    """Minimal extraction hook: one proposition node per input record.

    A complete system can replace this function with a parser that splits each
    record into atomic propositions while preserving the same output schema.
    """

    nodes = []
    for record in records:
        digest = hashlib.sha256(
            f"{record.record_id}|{record.text}".encode("utf-8")
        ).hexdigest()[:12]
        nodes.append(
            EvidenceNode(
                node_id=f"e_{digest}",
                text=record.text,
                effective_time=record.effective_time,
                source_type=record.source_type,
                validity_prior=_clip(record.validity_prior),
            )
        )
    return nodes


def build_g1(
    session_1_nodes: Sequence[EvidenceNode],
    dependencies: Sequence[DependencyEdge],
    solver: DUNESolver | None = None,
) -> EvidenceGraph:
    """Build and solve G1 before QA1."""

    graph = EvidenceGraph()
    for node in session_1_nodes:
        graph.add_node(copy.deepcopy(node))
    for dependency in dependencies:
        graph.add_edge(dependency)
    return (solver or DUNESolver()).solve(graph)


def build_g2(
    g1: EvidenceGraph,
    new_nodes: Sequence[EvidenceNode],
    new_dependencies: Sequence[DependencyEdge],
    solver: DUNESolver | None = None,
) -> EvidenceGraph:
    """Incrementally extend G1 with QA1 writeback and Session 2, then solve G2."""

    graph = g1.clone()
    for node in new_nodes:
        graph.add_node(copy.deepcopy(node))
    for dependency in new_dependencies:
        graph.add_edge(dependency)
    return (solver or DUNESolver()).solve(graph)


def rank_active_evidence(
    graph: EvidenceGraph,
    query: str,
    top_k: int = 5,
) -> list[tuple[EvidenceNode, float]]:
    """Retrieve lexical candidates, then rank them by propagated activity."""

    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    candidates = []
    for node in graph.nodes.values():
        node_terms = set(re.findall(r"[a-z0-9]+", node.text.lower()))
        union = query_terms | node_terms
        relevance = len(query_terms & node_terms) / len(union) if union else 0.0
        if relevance > 0.0:
            candidates.append((node, relevance))
    if not candidates:
        candidates = [(node, 0.0) for node in graph.nodes.values()]
    candidates.sort(
        key=lambda item: (item[0].activity, item[1], item[0].effective_time),
        reverse=True,
    )
    return [(node, node.activity) for node, _ in candidates[:top_k]]
