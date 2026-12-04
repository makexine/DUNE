from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List


RUNTIME_METADATA_POLICY = "blind_v1"

# These fields may remain in dataset rows and final evaluation outputs, but they
# must never enter memory records, graph nodes/edges, retrieval, or answer prompts.
EVALUATION_ONLY_KEYS = frozenset(
    {
        "answer",
        "ground_truth",
        "answer_old",
        "answer_new",
        "adversarial_answer",
        "category",
        "step",
        "probe_type",
        "hop_level",
        "derived_question_type",
        "depends_on",
        "depends_on_facts",
        "reasoning_sketch",
        "update_type",
        "cross_session_recompute",
        "source_nonliteral",
        "indirect_update_strategy",
        "should_uncertain",
        "should_uncertain_old",
        "should_uncertain_new",
        "max_session",
        "max_session_old",
        "max_session_new",
        "split_tag",
        "template_id",
        "leak_check_target",
        "logic_type",
        "domain_type",
        "episodic_update_operator",
        "multi_round_case",
        "update_rounds",
        "conflict_sources",
        "difficulty",
        "inspired_by",
        "call_sequence_old",
        "call_sequence_new",
        "train_messages_old",
        "train_messages_new",
        "answer_generation_old",
        "answer_generation_new",
        "session2_answer_exposed",
        "event_summary",
        "session_summary",
        "observation",
        "origin_ref",
        "domain",
        "ep_activity_type",
        "ep_corpus_idx",
        "ep_corpus_opening_mode",
        "ep_corpus_order",
        "ep_corpus_source",
        "ep_corpus_style",
        "ep_evidence_family",
        "ep_route_artifact",
        "ep_source_artifact",
        "ep_source_dataset",
        "ep_story_shape",
        "episodic_operator",
    }
)

RUNTIME_METADATA_KEYS = frozenset(
    {
        "dataset_key",
        "sample_id",
        "corpus_index",
        "batch_global_index",
        "conversation_index",
        "speaker",
        "speaker_slot",
        "timestamp",
        "session_id",
        "session_index",
        "event_phase",
        "event_order",
        "source_type",
        "qa_question",
        "response_channel",
        "memory_mode",
        "eval_round",
        "provenance_node_ids",
        "provenance_visible_node_ids",
        "provenance_source",
        "provenance_validated",
    }
)


def sanitize_runtime_metadata(metadata: Any) -> Dict[str, Any]:
    if not isinstance(metadata, Mapping):
        return {}
    return {key: value for key, value in metadata.items() if key in RUNTIME_METADATA_KEYS}


def find_evaluation_keys(value: Any, path: str = "$", *, limit: int = 32) -> List[str]:
    found: List[str] = []

    def visit(current: Any, current_path: str) -> None:
        if len(found) >= limit:
            return
        if isinstance(current, Mapping):
            for key, child in current.items():
                key_text = str(key)
                child_path = f"{current_path}.{key_text}"
                if key_text in EVALUATION_ONLY_KEYS:
                    found.append(child_path)
                    if len(found) >= limit:
                        return
                visit(child, child_path)
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes, bytearray)):
            for index, child in enumerate(current):
                visit(child, f"{current_path}[{index}]")
                if len(found) >= limit:
                    return

    visit(value, path)
    return found


def assert_runtime_blind(value: Any, *, context: str) -> None:
    violations = find_evaluation_keys(value)
    if violations:
        preview = ", ".join(violations[:8])
        raise ValueError(
            f"Evaluation-only metadata entered {context} under {RUNTIME_METADATA_POLICY}: {preview}"
        )
