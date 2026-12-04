"""Small DUNE lifecycle example with no external services."""

from dune_core import (
    DUNESolver,
    DependencyEdge,
    EvidenceNode,
    Relation,
    build_g1,
    build_g2,
    rank_active_evidence,
)


def node(node_id: str, text: str, time: int, source_type: str) -> EvidenceNode:
    return EvidenceNode(node_id, text, time, source_type)


def show(title: str, graph) -> None:
    print(f"\n{title}")
    for item in graph.nodes.values():
        print(
            f"{item.node_id:18} validity={item.validity:.3f} "
            f"currentness={item.currentness:.3f} activity={item.activity:.3f}"
        )


solver = DUNESolver()

meeting_old = node("meeting_old", "The meeting starts at 16:00.", 1, "session_1")
calendar_old = node("calendar_old", "The calendar confirms a 16:00 meeting.", 1, "session_1")
travel_time = node("travel_time", "Travel takes 45 minutes.", 1, "session_1")

g1 = build_g1(
    [meeting_old, calendar_old, travel_time],
    [DependencyEdge("calendar_old", "meeting_old", Relation.SUPPORTS)],
    solver,
)

# The model's real QA1 answer is written back after QA1 and records its premises.
qa1_answer = node("qa1_answer", "I should leave at 15:15.", 1, "qa_writeback")

# Session 2 is interpreted into a new source proposition. It supersedes only
# the matching old source; the obsolete QA1 answer changes through provenance.
meeting_new = node("meeting_new", "The meeting now starts at 15:30.", 2, "session_2")
g2 = build_g2(
    g1,
    [qa1_answer, meeting_new],
    [
        DependencyEdge("qa1_answer", "meeting_old", Relation.DEPENDS_ON),
        DependencyEdge("qa1_answer", "travel_time", Relation.DEPENDS_ON),
        DependencyEdge("meeting_new", "meeting_old", Relation.SUPERSEDES),
        DependencyEdge("meeting_new", "calendar_old", Relation.SUPERSEDES),
    ],
    solver,
)

show("G1: before QA1 writeback and Session 2", g1)
show("G2: after incremental maintenance and full-graph propagation", g2)

print("\nTop evidence for: When does the meeting start?")
for item, score in rank_active_evidence(g2, "When does the meeting start?", top_k=3):
    print(f"{score:.3f}  {item.text}")

assert g2.nodes["meeting_old"].currentness < 0.5
assert g2.nodes["calendar_old"].currentness < 0.5
assert g2.nodes["qa1_answer"].currentness <= g2.nodes["meeting_old"].currentness
assert g2.nodes["meeting_new"].activity > g2.nodes["meeting_old"].activity
