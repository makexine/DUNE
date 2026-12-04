from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

SUPPORT_RELATIONS = {"supports", "entails"}
CONFLICT_RELATIONS = {"contradicts"}
DEPENDENCY_RELATIONS = {"depends_on", "depends", "requires", "causes", "causal_support"}
SUPERSESSION_RELATIONS = {"supersedes", "replace", "replaces", "replacement", "updates"}
STRUCTURAL_RELATIONS = {"temporal_precedes"}
CANONICAL_RELATIONS = {"supports", "contradicts", "depends_on", "supersedes"}
EDGE_RULE_VERSION = "four_relation_rules_v12_lineage_projection"
ALL_RELATIONS = (
    SUPPORT_RELATIONS
    | CONFLICT_RELATIONS
    | DEPENDENCY_RELATIONS
    | SUPERSESSION_RELATIONS
    | STRUCTURAL_RELATIONS
)

UPDATE_MARKERS = (
    "actually",
    "corrected",
    "correction",
    "instead",
    "no longer",
    "rather than",
    "replaced",
    "revised",
    "update",
    "updated",
    "changed to",
    "changes the live path",
    "compliance changed",
    "controlling instruction",
    "final entry",
    "in favor of",
    "moved back",
    "moved forward",
    "moved to",
    "pushed back",
    "brought forward",
    "shifted by",
    "shifted to",
    "checked again",
    "confirmed that",
    "rather than",
    "new operational constraint",
    "now says",
    "approved wording",
    "policy override",
    "was provisional",
    "becomes",
    "turned out",
)
CAUSAL_RESULT_RE = re.compile(
    r"^\s*(?:as a result|consequently|therefore|thus|so\b)|"
    r"\b(?:this|that)\s+(?:caused|led to|resulted in|triggered|forced|made)\b",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*|[\u4e00-\u9fff]")
TIME_VALUE_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:AM|PM)?\b", re.IGNORECASE)
CODE_VALUE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
TOOL_VALUE_RE = re.compile(r"\b(?:api_[a-z0-9_]+|[a-z][a-z0-9_]*_api)\b", re.IGNORECASE)
NUMBER_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
DURATION_VALUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
CAPITALIZED_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-z]+|[A-Z]{2,}(?:-[A-Z0-9]+)+)"
    r"(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}(?:-[A-Z0-9]+)+)){0,4}\b"
)
STABLE_MAPPING_ARTIFACT_RE = re.compile(
    r"\b(?:bookmark|callback list|card|chart|checklist|guide|label sheet|list|note|page|roster|schedule|table)\b",
    re.IGNORECASE,
)
STABLE_MAPPING_RELATION_RE = re.compile(
    r"\b(?:assign(?:ed|s)?|belong(?:ed|s)?|correspond(?:ed|s)?|link(?:ed|s)?|"
    r"list(?:ed|s)?|map(?:ped|s)?|match(?:ed|es)?|pair(?:ed|s)?|place(?:d|s)?|send(?:s|ing)?|sent)\b|"
    r"\b(?:beside|inside|toward)\b",
    re.IGNORECASE,
)
STABLE_MAPPING_VALUE_RE = re.compile(
    r"\b(?:AL|ST)-[A-Z0-9-]+\b|"
    r"\b(?:Corridor|Desk|Locker|Queue|Resolution|Route|Slot|Station|Window)\s+[A-Z0-9-]+\b|"
    r"\bactivity\s+(?:completed|not completed)\b|"
    r"\b\d{1,2}:\d{2}\s*(?:AM|PM)\b",
    re.IGNORECASE,
)
CONTENT_STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "and",
    "are",
    "because",
    "before",
    "being",
    "but",
    "for",
    "from",
    "had",
    "has",
    "have",
    "into",
    "its",
    "later",
    "near",
    "not",
    "now",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "they",
    "this",
    "was",
    "were",
    "while",
    "with",
    "would",
}
LINEAGE_STOPWORDS = CONTENT_STOPWORDS | {
    "all",
    "already",
    "case",
    "continue",
    "current",
    "decision",
    "detail",
    "earlier",
    "final",
    "first",
    "information",
    "latest",
    "next",
    "record",
    "result",
    "right",
    "settled",
    "should",
    "use",
    "used",
    "using",
    "version",
}
ANCHOR_PREFIX_STOPWORDS = {
    "a",
    "an",
    "after",
    "at",
    "before",
    "by",
    "on",
    "someone",
    "that",
    "the",
    "this",
    "while",
}
STATE_VALUE_TOKENS = {
    "accepted",
    "approved",
    "authorized",
    "blocked",
    "closed",
    "denied",
    "disabled",
    "eligible",
    "enabled",
    "forbidden",
    "inactive",
    "ineligible",
    "invalid",
    "open",
    "permitted",
    "rejected",
    "required",
    "valid",
}
SOURCE_ACTIVE_RE = re.compile(
    r"\b(?:active|currently|current\s+(?:entry|holder|rule|state)|in force|operative|"
    r"present assignee|recorded as|starting point|version we have been using)\b",
    re.IGNORECASE,
)
DORMANT_VALUE_RE = re.compile(
    r"\b(?:candidate|dormant|draft|pending|possible exception|proposed|not yet)\b",
    re.IGNORECASE,
)
CONTROL_STATE_RE = re.compile(
    r"\b(?:only a candidate|current decision still uses|without treating it as active|"
    r"remains operative unless|until (?:it is )?formally activated|"
    r"until .* settles which version controls|alternative available if later evidence)\b",
    re.IGNORECASE,
)
CONDITIONAL_RULE_RE = re.compile(r"\b(?:if|only if|unless|provided that|when)\b", re.IGNORECASE)
STABLE_DEPENDENCY_RE = re.compile(
    r"\b(?:response map|only if|only after|only the active .* allowed|"
    r"use only the version .* active|authority chain|should be handled by|"
    r"action rule|conversion rule)\b",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(r"\b(?:no|not|never|no longer|cannot|can't|except|without)\b", re.IGNORECASE)
LINEAGE_UPDATE_RE = re.compile(
    r"\b(?:activat(?:e|ed|es|ing)|approved?|became effective|cleared sign-off|"
    r"ended|extra|fewer|final change|later draft|marked .*superseded|moved?|"
    r"new clue|now operative|passed|points back|retired|revised|rules? out|"
    r"shifted|subtract|took over|verification|withdraws?|within|earlier)\b",
    re.IGNORECASE,
)
NO_CHANGE_RE = re.compile(
    r"\b(?:nothing .* changed|has not changed|stays? the same|unchanged)\b",
    re.IGNORECASE,
)
DERIVED_QUESTION_RE = re.compile(
    r"\b(?:apply (?:the )?(?:same )?rule|downstream|knock-on|practical outcome|"
    r"what (?:decision|effect|outcome|result|time) .* follows?|what does that mean|"
    r"what .* follows from|resulting (?:decision|state|status|workflow)|"
    r"recalculat(?:e|ed|ing)|derived result|consequence)\b",
    re.IGNORECASE,
)


def _stable_id(parts: List[str]) -> str:
    src = "||".join(str(p) for p in parts)
    return hashlib.md5(src.encode("utf-8")).hexdigest()[:16]


def _norm(text: Any) -> str:
    txt = str(text or "").strip().lower()
    txt = re.sub(r"\s+", " ", txt)
    return txt


def _parse_ts(text: Optional[str]):
    if not text or not isinstance(text, str):
        return None
    for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _safe_float(v: Any, d: float) -> float:
    try:
        return float(v)
    except Exception:
        return d


def _clip01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _subject_pred_key(node: Dict[str, Any]) -> Tuple[str, str]:
    return _norm(node.get("subject")), _norm(node.get("predicate"))


def _spo_key(node: Dict[str, Any]) -> Tuple[str, str, str, bool]:
    return (
        _norm(node.get("subject")),
        _norm(node.get("predicate")),
        _norm(node.get("object")),
        bool(node.get("negated", False)),
    )


def _scope_key(node: Dict[str, Any]) -> str:
    return str(node.get("scope_id") or "__global__")


def _canonical_relation(value: Any) -> Optional[str]:
    relation = _norm(value)
    if relation in SUPPORT_RELATIONS:
        return "supports"
    if relation in CONFLICT_RELATIONS:
        return "contradicts"
    if relation in DEPENDENCY_RELATIONS:
        return "depends_on"
    if relation in SUPERSESSION_RELATIONS:
        return "supersedes"
    return None


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _newer_older(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    session_a = _int_or_none(a.get("session_index"))
    session_b = _int_or_none(b.get("session_index"))
    if session_a is not None and session_b is not None and session_a != session_b:
        return (a, b) if session_a > session_b else (b, a)

    time_a = _parse_ts(a.get("timestamp"))
    time_b = _parse_ts(b.get("timestamp"))
    if time_a is not None and time_b is not None and time_a != time_b:
        return (a, b) if time_a > time_b else (b, a)

    order_a = _int_or_none(a.get("event_order"))
    order_b = _int_or_none(b.get("event_order"))
    if order_a is not None and order_b is not None and order_a != order_b:
        return (a, b) if order_a > order_b else (b, a)
    return None


def _newer_session_pair(
    a: Dict[str, Any],
    b: Dict[str, Any],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    session_a = _int_or_none(a.get("session_index"))
    session_b = _int_or_none(b.get("session_index"))
    if session_a is None or session_b is None or session_a == session_b:
        return None
    return (a, b) if session_a > session_b else (b, a)


def _has_update_marker(node: Dict[str, Any]) -> bool:
    text = " ".join(
        _norm(node.get(key))
        for key in ("sentence_text", "predicate", "object", "memory_text")
    )
    return any(marker in text for marker in UPDATE_MARKERS)


def _content_tokens(node: Dict[str, Any]) -> set[str]:
    text = str(node.get("sentence_text") or node.get("object") or "")
    return {
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 2 and token.lower() not in CONTENT_STOPWORDS
    }


def _lineage_tokens(value: Any) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_RE.findall(str(value or ""))
        if len(token) > 2 and token.lower() not in LINEAGE_STOPWORDS
    }


def _ordered_tokens(node: Dict[str, Any]) -> List[str]:
    text = str(node.get("sentence_text") or node.get("object") or "")
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _longest_common_token_run_values(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    left = _ordered_tokens(a)
    right = _ordered_tokens(b)
    if not left or not right:
        return []
    previous = [0] * (len(right) + 1)
    longest = 0
    longest_end = 0
    for left_token in left:
        current = [0] * (len(right) + 1)
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current[index] = previous[index - 1] + 1
                if current[index] > longest:
                    longest = current[index]
                    longest_end = index
        previous = current
    return right[longest_end - longest : longest_end]


def _qa_metadata(node: Dict[str, Any]) -> Dict[str, Any]:
    metadata = node.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _is_qa_answer(node: Dict[str, Any]) -> bool:
    if node.get("source_type") != "qa_writeback":
        return False
    if node.get("qa_part") in {"answer", "question"}:
        return node.get("qa_part") == "answer"
    return bool(re.match(r"^\s*A\s*:", str(node.get("sentence_text") or ""), re.IGNORECASE))


def _metadata_node_ids(metadata: Dict[str, Any], key: str) -> List[str]:
    value = metadata.get(key)
    if isinstance(value, (str, bytes, bytearray)):
        return []
    try:
        items = list(value or [])
    except TypeError:
        return []
    node_ids = []
    seen = set()
    for item in items:
        node_id = str(item or "").strip()
        if not node_id or node_id in seen:
            continue
        seen.add(node_id)
        node_ids.append(node_id)
    return node_ids


def _qa_provenance_dependency_candidates(nodes: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    node_by_id = {
        str(node.get("node_id") or ""): node
        for node in nodes
        if node.get("node_id")
    }
    candidates: List[Dict[str, Any]] = []
    stats = Counter()
    qa_memory_ids = set()

    for answer_node in nodes:
        if not _is_qa_answer(answer_node):
            continue
        qa_memory_ids.add(str(answer_node.get("memory_id") or ""))
        metadata = _qa_metadata(answer_node)
        provenance_ids = _metadata_node_ids(metadata, "provenance_node_ids")
        if not provenance_ids:
            stats["answers_without_provenance"] += 1
            continue

        provenance_source = str(metadata.get("provenance_source") or "model_proposition_ids")
        confidence = 1.0 if provenance_source == "model_proposition_ids" else 0.85
        matched = 0
        for premise_id in provenance_ids:
            premise = node_by_id.get(premise_id)
            if premise is None or premise_id == str(answer_node.get("node_id") or ""):
                stats["unresolved_node_references"] += 1
                continue
            if _scope_key(premise) != _scope_key(answer_node):
                stats["cross_scope_references"] += 1
                continue
            edge = _candidate(
                answer_node,
                premise,
                "depends_on",
                confidence,
                "qa1_answer_provenance",
            )
            edge["source"] = "provenance"
            edge["evidence"].update(
                {
                    "qa_question": metadata.get("qa_question"),
                    "provenance_source": provenance_source,
                    "provenance_validated": bool(metadata.get("provenance_validated")),
                }
            )
            candidates.append(edge)
            matched += 1
        if matched:
            stats["answers_with_provenance"] += 1
            stats["matched_node_references"] += matched
        else:
            stats["answers_without_matched_provenance"] += 1

    stats["qa_writeback_memories"] = len(qa_memory_ids)
    return candidates, dict(stats)


def _value_groups_from_text(text: Any) -> Dict[str, set[str]]:
    text = str(text or "")
    times = {re.sub(r"\s+", "", value).lower() for value in TIME_VALUE_RE.findall(text)}
    codes = {value.lower() for value in CODE_VALUE_RE.findall(text)}
    tools = {value.lower() for value in TOOL_VALUE_RE.findall(text)}
    numbers = {value.lower() for value in NUMBER_VALUE_RE.findall(text)}
    durations = {re.sub(r"\s+", " ", value).lower() for value in DURATION_VALUE_RE.findall(text)}
    proper = set()
    for match in CAPITALIZED_PHRASE_RE.finditer(text):
        words = match.group(0).strip().split()
        while words and words[0].lower() in ANCHOR_PREFIX_STOPWORDS:
            words.pop(0)
        if len(words) < 2:
            continue
        proper.add(" ".join(words).lower())
    return {
        "time": times,
        "code": codes,
        "tool": tools,
        "number": numbers,
        "duration": durations,
        "proper": proper,
    }


def _value_groups(node: Dict[str, Any]) -> Dict[str, set[str]]:
    return _value_groups_from_text(node.get("sentence_text") or node.get("object") or "")


def _is_stable_mapping(node: Dict[str, Any]) -> bool:
    text = str(node.get("sentence_text") or node.get("object") or "")
    if not text:
        return False
    if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\s*/\s*AL-[A-Z0-9-]+\b", text):
        return True
    values = {_norm(value) for value in STABLE_MAPPING_VALUE_RE.findall(text)}
    return (
        len(values) >= 2
        and bool(STABLE_MAPPING_ARTIFACT_RE.search(text))
        and bool(STABLE_MAPPING_RELATION_RE.search(text))
    )


def _value_update_score(newer: Dict[str, Any], older: Dict[str, Any]) -> float:
    if _is_stable_mapping(older):
        return 0.0
    if older.get("source_type") == "qa_writeback" and not _is_qa_answer(older):
        return 0.0
    has_update_marker = _has_update_marker(newer)
    new_groups = _value_groups(newer)
    old_groups = _value_groups(older)
    new_subject, new_predicate = _subject_pred_key(newer)
    old_subject, old_predicate = _subject_pred_key(older)
    same_slot = bool(
        new_subject
        and old_subject
        and new_subject == old_subject
        and (
            new_predicate == old_predicate
            or new_predicate in {"correct", "update", "change", "replace"}
        )
    )
    shared_typed_values = any(new_groups[kind] & old_groups[kind] for kind in new_groups)
    shared_tokens = _content_tokens(newer) & _content_tokens(older)
    if not same_slot and not shared_typed_values and len(shared_tokens) < (2 if has_update_marker else 3):
        return 0.0
    score = 0.0
    for kind in ("time", "code", "tool", "number", "duration", "proper"):
        new_values = new_groups[kind]
        old_values = old_groups[kind]
        if not new_values or not old_values or not (new_values - old_values):
            continue
        if new_values & old_values:
            score = max(score, 1.0 + 0.15 * len(new_values & old_values))
        elif kind in {"time", "code", "tool", "number", "duration"} and (same_slot or has_update_marker):
            score = max(score, 0.9)
    new_tools = [value.lower() for value in TOOL_VALUE_RE.findall(str(newer.get("sentence_text") or ""))]
    old_tools = [value.lower() for value in TOOL_VALUE_RE.findall(str(older.get("sentence_text") or ""))]
    if new_tools and old_tools and new_tools != old_tools and set(new_tools) & set(old_tools):
        score = max(score, 1.15)
    common_run = _longest_common_token_run_values(newer, older)
    if len(common_run) >= 4 and set(common_run) & STATE_VALUE_TOKENS:
        score = max(score, min(1.15, 0.78 + 0.05 * (len(common_run) - 4)))
    if score > 0.0:
        score += min(0.3, 0.05 * len(shared_tokens))
        if has_update_marker:
            score += 0.1
    return score


def _cross_speaker_support(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], float]]:
    if _int_or_none(a.get("session_index")) != _int_or_none(b.get("session_index")):
        return None
    speaker_a = _norm(a.get("speaker"))
    speaker_b = _norm(b.get("speaker"))
    if speaker_a == speaker_b or {speaker_a, speaker_b} != {"user", "assistant"}:
        return None
    tokens_a = _content_tokens(a)
    tokens_b = _content_tokens(b)
    shared = tokens_a & tokens_b
    union = tokens_a | tokens_b
    if len(shared) < 3 or not union:
        return None
    jaccard = len(shared) / len(union)
    if jaccard < 0.14:
        return None
    source, target = (a, b) if speaker_a == "user" else (b, a)
    return source, target, min(0.82, 0.58 + jaccard)


def _is_adjacent_result(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if str(a.get("memory_id") or "") != str(b.get("memory_id") or ""):
        return False
    sentence_a = _int_or_none(a.get("sentence_index"))
    sentence_b = _int_or_none(b.get("sentence_index"))
    if sentence_a is None or sentence_b is None or sentence_b != sentence_a + 1:
        return False
    return bool(CAUSAL_RESULT_RE.search(str(b.get("sentence_text") or "")))


def _candidate(
    src: Dict[str, Any],
    dst: Dict[str, Any],
    relation_type: str,
    confidence: float,
    rule: str,
) -> Dict[str, Any]:
    return {
        "src_node_id": src.get("node_id"),
        "dst_node_id": dst.get("node_id"),
        "relation_type": relation_type,
        "confidence": confidence,
        "direction": "symmetric" if relation_type == "contradicts" else "directed",
        "source": "rule",
        "evidence": {
            "src_memory_id": src.get("memory_id"),
            "dst_memory_id": dst.get("memory_id"),
            "rule": rule,
        },
    }


def _answer_core_text(value: Any) -> str:
    text = re.sub(r"^\s*A\s*:\s*", "", str(value or ""), flags=re.IGNORECASE).strip()
    parts = re.split(r"\s*[,;]\s*(?=(?:as|because|since|while)\b)", text, maxsplit=1, flags=re.IGNORECASE)
    return parts[0].strip()


def _source_anchor_score(answer_text: str, question: str, premise: Dict[str, Any]) -> float:
    if premise.get("source_type") == "qa_writeback" or _int_or_none(premise.get("session_index")) != 1:
        return 0.0

    premise_text = str(premise.get("sentence_text") or premise.get("object") or "")
    answer_core = _answer_core_text(answer_text)
    if STABLE_DEPENDENCY_RE.search(premise_text):
        return 0.0
    answer_tokens = _lineage_tokens(answer_core)
    premise_tokens = _lineage_tokens(premise_text)
    shared_tokens = answer_tokens & premise_tokens
    answer_norm = _norm(answer_core).strip(" .,:;!?")
    premise_norm = _norm(premise_text).strip(" .,:;!?")
    exact_phrase = bool(
        len(answer_norm) >= 4
        and (answer_norm in premise_norm or premise_norm in answer_norm)
    )

    answer_values = _value_groups_from_text(answer_core)
    premise_values = _value_groups_from_text(premise_text)
    typed_overlap = sum(
        min(2, len(answer_values[kind] & premise_values[kind]))
        for kind in ("time", "code", "tool", "number", "duration")
    )
    if len(shared_tokens) < 2 and not exact_phrase and not typed_overlap:
        return 0.0

    shorter_coverage = len(shared_tokens) / max(1, min(len(answer_tokens), len(premise_tokens)))
    answer_recall = len(shared_tokens) / max(1, len(answer_tokens))
    question_tokens = _lineage_tokens(question)
    question_overlap = len(question_tokens & premise_tokens) / max(1, len(question_tokens))
    score = 0.9 * shorter_coverage + 0.55 * answer_recall + 0.25 * question_overlap
    score += 0.75 * min(1, typed_overlap)
    if exact_phrase:
        score += 0.9
    if SOURCE_ACTIVE_RE.search(premise_text):
        score += 0.25
    if DORMANT_VALUE_RE.search(premise_text):
        score -= 0.65
    if bool(NEGATION_RE.search(answer_core)) != bool(NEGATION_RE.search(premise_text)):
        score -= 0.75
    if re.match(r"^\s*(?:yes|no)\b", answer_core, re.IGNORECASE) and CONDITIONAL_RULE_RE.search(premise_text):
        score -= 0.55
    elif CONDITIONAL_RULE_RE.search(premise_text) and not exact_phrase:
        score -= 0.7
    return score


def _is_lineage_update_node(node: Dict[str, Any]) -> bool:
    if node.get("source_type") == "qa_writeback":
        return False
    if (_int_or_none(node.get("session_index")) or 0) < 2:
        return False
    text = str(node.get("sentence_text") or node.get("object") or "")
    normalized = _norm(text)
    specific_update = bool(
        re.search(
            r"\b(?:activat(?:e|ed|es|ing)|ended|moved?|retired|rules? out|shifted|subtract|"
            r"superseded|took over|withdraws?)\b",
            text,
            re.IGNORECASE,
        )
    )
    if NO_CHANGE_RE.search(text) and not specific_update:
        return False
    return any(marker in normalized for marker in UPDATE_MARKERS) or bool(LINEAGE_UPDATE_RE.search(text))


def _update_relevance_score(update: Dict[str, Any], premise: Dict[str, Any], question: str) -> float:
    update_text = str(update.get("sentence_text") or update.get("object") or "")
    update_tokens = _lineage_tokens(update_text)
    premise_tokens = _lineage_tokens(premise.get("sentence_text") or premise.get("object") or "")
    question_tokens = _lineage_tokens(question)
    target_tokens = premise_tokens | question_tokens
    shared_target = update_tokens & target_tokens

    update_values = _value_groups_from_text(update_text)
    premise_values = _value_groups(premise)
    typed_bridge = bool(
        (update_values["duration"] and premise_values["time"])
        or any(update_values[kind] & premise_values[kind] for kind in ("code", "tool", "proper"))
    )
    if not shared_target and not typed_bridge:
        return 0.0

    premise_overlap = len(update_tokens & premise_tokens) / max(1, len(premise_tokens))
    question_overlap = len(update_tokens & question_tokens) / max(1, len(question_tokens))
    score = 0.35 + min(0.6, 0.14 * len(shared_target))
    score += 0.35 * premise_overlap + 0.25 * question_overlap
    if typed_bridge:
        score += 0.25
    if str(update.get("speaker_slot") or "") == "speaker_1":
        score += 0.08
    specific_update = bool(
        re.search(
            r"\b(?:activat(?:e|ed|es|ing)|ended|moved?|retired|rules? out|shifted|subtract|"
            r"superseded|took over|withdraws?)\b",
            update_text,
            re.IGNORECASE,
        )
    )
    if specific_update:
        score += 0.2
    if NO_CHANGE_RE.search(update_text) and not specific_update:
        score -= 0.2
    return score


def _qa_answer_lineage_candidates(nodes: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    answer_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        if not _is_qa_answer(node):
            continue
        answer_groups[(_scope_key(node), str(node.get("memory_id") or ""))].append(node)

    grouped_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (scope_id, memory_id), answer_nodes in answer_groups.items():
        ordered_nodes = sorted(
            answer_nodes,
            key=lambda node: (
                _int_or_none(node.get("sentence_index")) or 0,
                str(node.get("node_id") or ""),
            ),
        )
        metadata = _qa_metadata(ordered_nodes[0])
        grouped_by_scope[scope_id].append(
            {
                "memory_id": memory_id,
                "nodes": ordered_nodes,
                "question": str(metadata.get("qa_question") or ""),
                "event_order": min(
                    (_int_or_none(node.get("event_order")) or 0 for node in ordered_nodes),
                    default=0,
                ),
                "provenance_ids": set(_metadata_node_ids(metadata, "provenance_node_ids")),
            }
        )

    candidates: List[Dict[str, Any]] = []
    stats = Counter()
    for groups in grouped_by_scope.values():
        ordered_groups = sorted(groups, key=lambda group: (group["event_order"], group["memory_id"]))
        for index, dependent_group in enumerate(ordered_groups):
            question = dependent_group["question"]
            if index == 0 or not DERIVED_QUESTION_RE.search(question):
                continue
            earlier_groups = ordered_groups[:index]
            question_tokens = _lineage_tokens(question)

            def antecedent_score(group: Dict[str, Any]) -> Tuple[int, int, int]:
                shared_provenance = len(dependent_group["provenance_ids"] & group["provenance_ids"])
                shared_question = len(question_tokens & _lineage_tokens(group["question"]))
                return shared_provenance, shared_question, group["event_order"]

            antecedent = max(earlier_groups, key=antecedent_score)
            for dependent_node in dependent_group["nodes"]:
                for antecedent_node in antecedent["nodes"]:
                    edge = _candidate(
                        dependent_node,
                        antecedent_node,
                        "depends_on",
                        0.92,
                        "qa_writeback_question_lineage",
                    )
                    edge["source"] = "question_lineage"
                    edge["evidence"].update(
                        {
                            "dependent_question": question,
                            "antecedent_question": antecedent["question"],
                        }
                    )
                    candidates.append(edge)
                    stats["qa_answer_lineage_edges"] += 1
            stats["dependent_qa_memories"] += 1
    return candidates, dict(stats)


def _qa_provenance_source_update_candidates(
    nodes: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    node_by_id = {
        str(node.get("node_id") or ""): node
        for node in nodes
        if node.get("node_id")
    }
    nodes_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    answer_nodes_by_memory: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        nodes_by_scope[_scope_key(node)].append(node)
        if _is_qa_answer(node):
            answer_nodes_by_memory[str(node.get("memory_id") or "")].append(node)

    candidates: List[Dict[str, Any]] = []
    stats = Counter()
    seen_targets = set()
    for memory_id, answer_nodes in answer_nodes_by_memory.items():
        ordered_answer_nodes = sorted(
            answer_nodes,
            key=lambda node: (
                _int_or_none(node.get("sentence_index")) or 0,
                str(node.get("node_id") or ""),
            ),
        )
        answer_text = " ".join(
            re.sub(r"^\s*A\s*:\s*", "", str(node.get("sentence_text") or ""), flags=re.IGNORECASE).strip()
            for node in ordered_answer_nodes
            if str(node.get("sentence_text") or "").strip()
        ).strip()
        metadata = _qa_metadata(ordered_answer_nodes[0])
        question = str(metadata.get("qa_question") or "")
        provenance_ids = _metadata_node_ids(metadata, "provenance_node_ids")
        provenance_nodes = [
            node_by_id[node_id]
            for node_id in provenance_ids
            if node_id in node_by_id
            and node_by_id[node_id].get("source_type") != "qa_writeback"
            and (_int_or_none(node_by_id[node_id].get("session_index")) or 0) == 1
        ]
        if not provenance_nodes:
            stats["answers_without_source_provenance"] += 1
            continue

        ranked_anchors = sorted(
            (
                (_source_anchor_score(answer_text, question, premise), premise)
                for premise in provenance_nodes
            ),
            key=lambda item: (item[0], str(item[1].get("node_id") or "")),
            reverse=True,
        )
        best_score = ranked_anchors[0][0] if ranked_anchors else 0.0
        selected_anchors = [
            premise
            for score, premise in ranked_anchors
            if score >= max(0.65, best_score - 0.25)
        ][:3]

        update_pool = [
            update
            for update in nodes_by_scope.get(_scope_key(provenance_nodes[0]), [])
            if _is_lineage_update_node(update)
        ]
        if not selected_anchors and not DERIVED_QUESTION_RE.search(question):
            fallback_anchors = []
            for premise in provenance_nodes:
                premise_text = str(premise.get("sentence_text") or premise.get("object") or "")
                if STABLE_DEPENDENCY_RE.search(premise_text):
                    continue
                best_update_score = max(
                    (_update_relevance_score(update, premise, question) for update in update_pool),
                    default=0.0,
                )
                fallback_anchors.append((best_update_score, premise))
            fallback_anchors.sort(
                key=lambda item: (item[0], str(item[1].get("node_id") or "")),
                reverse=True,
            )
            if fallback_anchors and fallback_anchors[0][0] >= 0.55:
                fallback_best = fallback_anchors[0][0]
                selected_anchors = [fallback_anchors[0][1]]
                stats["fallback_source_anchors"] += len(selected_anchors)

        question_tokens = _lineage_tokens(question)
        for premise in provenance_nodes:
            premise_text = str(premise.get("sentence_text") or premise.get("object") or "")
            if not CONTROL_STATE_RE.search(premise_text):
                continue
            if question_tokens and not (question_tokens & _lineage_tokens(premise_text)):
                continue
            if premise not in selected_anchors:
                selected_anchors.append(premise)

        if selected_anchors:
            best_anchor = selected_anchors[0]
            expansion_floor = 0.65
            for premise in nodes_by_scope.get(_scope_key(best_anchor), []):
                if premise in selected_anchors:
                    continue
                if premise.get("source_type") == "qa_writeback":
                    continue
                if (_int_or_none(premise.get("session_index")) or 0) != 1:
                    continue
                if _source_anchor_score(answer_text, question, premise) >= expansion_floor:
                    selected_anchors.append(premise)
                if len(selected_anchors) >= 4:
                    break

        if not selected_anchors:
            stats["answers_without_source_anchor"] += 1
            continue

        stats["answers_with_source_anchor"] += 1
        group_ranked_updates = sorted(
            (
                (
                    max(
                        _update_relevance_score(update, premise, question)
                        for premise in selected_anchors
                    ),
                    update,
                )
                for update in update_pool
            ),
            key=lambda item: (item[0], _int_or_none(item[1].get("event_order")) or 0),
            reverse=True,
        )
        group_best_score = group_ranked_updates[0][0] if group_ranked_updates else 0.0
        group_updates = [
            update
            for score, update in group_ranked_updates
            if score >= max(0.55, group_best_score - 0.2)
        ][:2]
        for premise in selected_anchors:
            premise_id = str(premise.get("node_id") or "")
            if not premise_id or premise_id in seen_targets:
                continue
            ranked_updates = sorted(
                (
                    (_update_relevance_score(update, premise, question), update)
                    for update in nodes_by_scope.get(_scope_key(premise), [])
                    if _is_lineage_update_node(update)
                ),
                key=lambda item: (item[0], _int_or_none(item[1].get("event_order")) or 0),
                reverse=True,
            )
            if ranked_updates and ranked_updates[0][0] >= 0.55:
                best_update_score = ranked_updates[0][0]
                matched_updates = [
                    update
                    for score, update in ranked_updates
                    if score >= max(0.55, best_update_score - 0.2)
                ][:2]
                bridged_update = False
            elif group_updates:
                best_update_score = group_best_score
                matched_updates = group_updates
                bridged_update = True
            else:
                stats["anchors_without_update_match"] += 1
                continue
            for update in matched_updates:
                update_score = _update_relevance_score(update, premise, question)
                effective_update_score = best_update_score if bridged_update else update_score
                confidence = min(0.98, 0.8 + 0.06 * min(2.0, effective_update_score))
                edge = _candidate(
                    update,
                    premise,
                    "supersedes",
                    confidence,
                    "qa1_provenance_source_update",
                )
                edge["source"] = "provenance_update"
                edge["evidence"].update(
                    {
                        "qa_memory_id": memory_id,
                        "qa_question": question,
                        "answer_anchor_score": round(_source_anchor_score(answer_text, question, premise), 4),
                        "update_relevance_score": round(update_score, 4),
                        "provenance_bridge": bridged_update,
                        "historical_operand": True,
                    }
                )
                candidates.append(edge)
                stats["source_update_edges"] += 1
            seen_targets.add(premise_id)
            stats["source_anchor_nodes"] += 1

    return candidates, dict(stats)


def _rule_candidate_relations(a: Dict[str, Any], b: Dict[str, Any]) -> List[Dict[str, Any]]:
    if a.get("source_type") == "qa_writeback" or b.get("source_type") == "qa_writeback":
        return []

    sa, pa, oa, na = _spo_key(a)
    sb, pb, ob, nb = _spo_key(b)
    if not (sa or pa or oa) or not (sb or pb or ob):
        return []

    candidates: List[Dict[str, Any]] = []

    if sa == sb and pa == pb:
        if (oa != ob and oa and ob) or (na != nb):
            ordered = _newer_session_pair(a, b)
            if ordered is not None:
                newer, older = ordered
                candidates.append(_candidate(newer, older, "supersedes", 0.88, "newer_slot_value"))
            else:
                candidates.append(_candidate(a, b, "contradicts", 0.82, "same_slot_conflict"))
            return candidates
        if oa == ob and na == nb:
            ordered = _newer_older(a, b)
            if ordered is None:
                candidates.append(_candidate(a, b, "supports", 0.72, "same_proposition"))
                candidates.append(_candidate(b, a, "supports", 0.72, "same_proposition"))
            else:
                older, newer = ordered[1], ordered[0]
                candidates.append(_candidate(older, newer, "supports", 0.72, "repeated_proposition"))
            return candidates

    if _is_adjacent_result(a, b):
        candidates.append(_candidate(b, a, "depends_on", 0.7, "explicit_result_connector"))
    elif _is_adjacent_result(b, a):
        candidates.append(_candidate(a, b, "depends_on", 0.7, "explicit_result_connector"))

    ordered = _newer_session_pair(a, b)
    if ordered is not None:
        newer, older = ordered
        newer_subject, newer_predicate = _subject_pred_key(newer)
        older_subject, older_predicate = _subject_pred_key(older)
        if (
            _has_update_marker(newer)
            and not _is_stable_mapping(older)
            and newer_subject
            and older_subject
            and newer_subject == older_subject
            and (newer_predicate == older_predicate or newer_predicate in {"correct", "update", "change", "replace"})
        ):
            candidates.append(_candidate(newer, older, "supersedes", 0.76, "explicit_update_marker"))

        value_update_score = _value_update_score(newer, older)
        if value_update_score > 0.0:
            supersedes = _candidate(newer, older, "supersedes", min(0.9, 0.62 + 0.12 * value_update_score), "value_update")
            supersedes["evidence"]["match_score"] = round(value_update_score, 4)
            candidates.append(supersedes)

    support = _cross_speaker_support(a, b)
    if support is not None:
        source, target, confidence = support
        candidates.append(_candidate(source, target, "supports", confidence, "cross_speaker_corroboration"))

    return candidates


def build_state_graph(
    nodes: List[Dict[str, Any]],
    *,
    edge_mode: str = "hybrid",
    llm_labeler: Optional[Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    llm_max_edges: int = 8,
    edge_threshold: float = 0.6,
    candidate_node_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    uniq_nodes = []
    seen_n = set()
    for n in nodes or []:
        nid = str(n.get("node_id") or "").strip()
        if not nid or nid in seen_n:
            continue
        seen_n.add(nid)
        node = dict(n)
        node["stable_mapping"] = bool(node.get("stable_mapping") or _is_stable_mapping(node))
        uniq_nodes.append(node)

    incremental_node_ids = None
    if candidate_node_ids is not None:
        incremental_node_ids = {
            str(node_id).strip()
            for node_id in candidate_node_ids
            if str(node_id).strip()
        }

    def touches_increment(candidate: Dict[str, Any]) -> bool:
        if incremental_node_ids is None:
            return True
        return (
            str(candidate.get("src_node_id") or "") in incremental_node_ids
            or str(candidate.get("dst_node_id") or "") in incremental_node_ids
        )

    source_update_candidates, source_update_stats = _qa_provenance_source_update_candidates(uniq_nodes)
    candidates = [candidate for candidate in source_update_candidates if touches_increment(candidate)]
    for i in range(len(uniq_nodes)):
        for j in range(i + 1, len(uniq_nodes)):
            a = uniq_nodes[i]
            b = uniq_nodes[j]
            if incremental_node_ids is not None and not (
                str(a.get("node_id") or "") in incremental_node_ids
                or str(b.get("node_id") or "") in incremental_node_ids
            ):
                continue
            candidates.extend(_rule_candidate_relations(a, b))

    node_by_id = {str(node.get("node_id") or ""): node for node in uniq_nodes}
    value_update_pairs: Dict[str, List[Tuple[int, float, str]]] = defaultdict(list)
    for cand in candidates:
        evidence = cand.get("evidence") or {}
        if evidence.get("rule") != "value_update" or cand.get("relation_type") != "supersedes":
            continue
        target = node_by_id.get(str(cand.get("dst_node_id") or "")) or {}
        target_priority = 2 if _is_qa_answer(target) else 1
        value_update_pairs[str(cand.get("src_node_id") or "")].append(
            (
                target_priority,
                _safe_float(evidence.get("match_score"), 0.0),
                str(cand.get("dst_node_id") or ""),
            )
        )
    allowed_value_updates = {
        (src_id, dst_id)
        for src_id, pairs in value_update_pairs.items()
        for _, _, dst_id in sorted(pairs, reverse=True)[:4]
    }
    if value_update_pairs:
        candidates = [
            cand
            for cand in candidates
            if (cand.get("evidence") or {}).get("rule") != "value_update"
            or (
                str(cand.get("src_node_id") or ""),
                str(cand.get("dst_node_id") or ""),
            )
            in allowed_value_updates
        ]

    provenance_candidates, provenance_stats = _qa_provenance_dependency_candidates(uniq_nodes)
    candidates.extend(candidate for candidate in provenance_candidates if touches_increment(candidate))
    qa_lineage_candidates, qa_lineage_stats = _qa_answer_lineage_candidates(uniq_nodes)
    candidates.extend(candidate for candidate in qa_lineage_candidates if touches_increment(candidate))

    if edge_mode in {"hybrid", "llm"} and llm_labeler and candidates:
        # Label only strongest candidates to control cost.
        ranked = sorted(
            (
                candidate
                for candidate in candidates
                if candidate.get("source") not in {"provenance", "provenance_update", "question_lineage"}
            ),
            key=lambda x: _safe_float(x.get("confidence"), 0.0),
            reverse=True,
        )
        for cand in ranked[: max(0, int(llm_max_edges))]:
            src = next((n for n in uniq_nodes if n.get("node_id") == cand["src_node_id"]), None)
            dst = next((n for n in uniq_nodes if n.get("node_id") == cand["dst_node_id"]), None)
            if not src or not dst:
                continue
            llm_out = llm_labeler(src, dst, cand)
            if not llm_out:
                continue
            relation = _canonical_relation(llm_out.get("relation_type") or cand["relation_type"])
            if relation not in CANONICAL_RELATIONS:
                relation = cand["relation_type"]
            confidence = _safe_float(llm_out.get("confidence"), cand["confidence"])
            keep = llm_out.get("keep")
            if isinstance(keep, bool) and not keep:
                cand["drop"] = True
                cand["source"] = "llm"
                continue
            cand["relation_type"] = relation
            cand["confidence"] = confidence
            cand["source"] = "llm"

    edges = []
    seen_e = set()
    dropped = 0
    for cand in candidates:
        if cand.get("drop"):
            dropped += 1
            continue
        conf = _safe_float(cand.get("confidence"), 0.0)
        if conf < edge_threshold:
            dropped += 1
            continue
        relation_type = _canonical_relation(cand.get("relation_type"))
        if relation_type not in CANONICAL_RELATIONS:
            dropped += 1
            continue
        key = (cand["src_node_id"], cand["dst_node_id"], relation_type)
        if key in seen_e:
            continue
        seen_e.add(key)
        edge_id = "edge_" + _stable_id([cand["src_node_id"], cand["dst_node_id"], cand["relation_type"]])
        edges.append(
            {
                "edge_id": edge_id,
                "src_node_id": cand["src_node_id"],
                "dst_node_id": cand["dst_node_id"],
                "relation_type": relation_type,
                "confidence": round(conf, 4),
                "direction": cand.get("direction") or ("symmetric" if relation_type == "contradicts" else "directed"),
                "source": cand.get("source", "rule"),
                "evidence": cand.get("evidence") or {},
            }
        )

    historical_operand_node_ids = {
        str(edge.get("dst_node_id") or "")
        for edge in edges
        if edge.get("relation_type") == "supersedes"
        and (edge.get("evidence") or {}).get("historical_operand")
    }
    for node in uniq_nodes:
        node["historical_operand"] = str(node.get("node_id") or "") in historical_operand_node_ids

    relation_counts = Counter(edge.get("relation_type") for edge in edges)
    return {
        "nodes": uniq_nodes,
        "edges": edges,
        "stats": {
            "nodes": len(uniq_nodes),
            "candidate_edges": len(candidates),
            "edges": len(edges),
            "dropped_edges": dropped,
            "edge_mode": edge_mode,
            "relation_counts": dict(relation_counts),
            "provenance": provenance_stats,
            "provenance_source_updates": source_update_stats,
            "qa_answer_lineage": qa_lineage_stats,
            "incremental_candidate_nodes": (
                len(incremental_node_ids) if incremental_node_ids is not None else None
            ),
        },
    }


def _initial_belief(node: Dict[str, Any]) -> float:
    confidence = _clip01(_safe_float(node.get("confidence"), 0.6))
    belief = 0.5 + 0.45 * confidence
    source_type = _norm(node.get("source_type"))
    if source_type == "qa_writeback":
        belief = 0.5 + 0.72 * (belief - 0.5)
    elif source_type == "internal":
        belief = 0.5 + 0.55 * (belief - 0.5)
    if node.get("modality"):
        belief = 0.5 + 0.85 * (belief - 0.5)
    return _clip01(belief)


def _prepare_hlmrf_edges(
    edges: List[Dict[str, Any]],
    node_index: Dict[str, int],
    *,
    propagation_strength: float,
    support_weight: float,
    conflict_weight: float,
    causal_weight: float,
    dependency_weight: Optional[float],
    supersede_weight: float,
) -> Tuple[List[Tuple[str, int, int, float]], Dict[str, int]]:
    resolved_dependency_weight = causal_weight if dependency_weight is None else dependency_weight
    relation_weights = {
        "supports": max(0.0, support_weight),
        "contradicts": max(0.0, conflict_weight),
        "depends_on": max(0.0, resolved_dependency_weight),
        "supersedes": max(0.0, supersede_weight),
    }
    prepared = []
    relation_counts: Counter[str] = Counter()
    for edge in edges:
        src_id = str(edge.get("src_node_id") or "")
        dst_id = str(edge.get("dst_node_id") or "")
        if src_id not in node_index or dst_id not in node_index or src_id == dst_id:
            continue
        relation = _canonical_relation(edge.get("relation_type"))
        if relation not in CANONICAL_RELATIONS:
            continue
        confidence = _clip01(_safe_float(edge.get("confidence"), 0.6))
        weight = propagation_strength * relation_weights[relation] * confidence
        if weight <= 0.0:
            continue
        prepared.append((relation, node_index[src_id], node_index[dst_id], weight))
        relation_counts[relation] += 1
    return prepared, dict(relation_counts)


def _hlmrf_objective_gradient(
    beliefs: List[float],
    currentness: List[float],
    priors: List[float],
    prepared_edges: List[Tuple[str, int, int, float]],
    *,
    prior_weight: float,
    current_prior_weight: float,
    supersede_source_beliefs: Optional[List[float]],
    with_gradient: bool,
) -> Tuple[float, Optional[List[float]], Optional[List[float]], Dict[str, float]]:
    belief_gradient = [0.0] * len(beliefs) if with_gradient else None
    current_gradient = [0.0] * len(currentness) if with_gradient else None
    prior_loss = 0.0
    current_prior_loss = 0.0
    relation_loss: Dict[str, float] = {relation: 0.0 for relation in CANONICAL_RELATIONS}

    for index, value in enumerate(beliefs):
        residual = value - priors[index]
        prior_loss += 0.5 * prior_weight * residual * residual
        if belief_gradient is not None:
            belief_gradient[index] += prior_weight * residual

    for index, value in enumerate(currentness):
        residual = value - 1.0
        current_prior_loss += 0.5 * current_prior_weight * residual * residual
        if current_gradient is not None:
            current_gradient[index] += current_prior_weight * residual

    for relation, src_index, dst_index, weight in prepared_edges:
        if relation == "supports":
            violation = beliefs[src_index] - beliefs[dst_index]
            if violation <= 0.0:
                continue
            loss = 0.5 * weight * violation * violation
            relation_loss[relation] += loss
            if belief_gradient is not None:
                delta = weight * violation
                belief_gradient[src_index] += delta
                belief_gradient[dst_index] -= delta
        elif relation == "contradicts":
            violation = beliefs[src_index] + beliefs[dst_index] - 1.0
            if violation <= 0.0:
                continue
            loss = 0.5 * weight * violation * violation
            relation_loss[relation] += loss
            if belief_gradient is not None:
                delta = weight * violation
                belief_gradient[src_index] += delta
                belief_gradient[dst_index] += delta
        elif relation == "supersedes":
            if supersede_source_beliefs is None:
                continue
            source_belief = _clip01(supersede_source_beliefs[src_index])
            violation = source_belief + currentness[dst_index] - 1.0
            if violation <= 0.0:
                continue
            loss = 0.5 * weight * violation * violation
            relation_loss[relation] += loss
            if current_gradient is not None:
                current_gradient[dst_index] += weight * violation
        elif relation == "depends_on":
            violation = currentness[src_index] - currentness[dst_index]
            if violation <= 0.0:
                continue
            loss = 0.5 * weight * violation * violation
            relation_loss[relation] += loss
            if current_gradient is not None:
                delta = weight * violation
                current_gradient[src_index] += delta
                current_gradient[dst_index] -= delta

    objective = prior_loss + current_prior_loss + sum(relation_loss.values())
    breakdown = {
        "prior": prior_loss,
        "current_prior": current_prior_loss,
        **relation_loss,
    }
    return objective, belief_gradient, current_gradient, breakdown


def _solve_hlmrf_currentness(
    node_count: int,
    beliefs: List[float],
    prepared_edges: List[Tuple[str, int, int, float]],
    *,
    current_prior_weight: float,
    max_iters: int,
    convergence_eps: float,
    initial_currentness: Optional[List[float]] = None,
) -> Tuple[List[float], int, float, bool]:
    superseding_factors: List[List[Tuple[float, float]]] = [[] for _ in range(node_count)]
    prerequisites: List[List[Tuple[int, float]]] = [[] for _ in range(node_count)]
    for relation, src_index, dst_index, weight in prepared_edges:
        if relation == "supersedes":
            superseding_factors[dst_index].append((_clip01(beliefs[src_index]), weight))
        elif relation == "depends_on":
            prerequisites[src_index].append((dst_index, weight))

    if initial_currentness is not None and len(initial_currentness) == node_count:
        currentness = [_clip01(_safe_float(value, 1.0)) for value in initial_currentness]
    else:
        currentness = [1.0] * node_count
    converged = False
    final_residual = 0.0
    iterations_used = 0
    for _ in range(max_iters):
        iterations_used += 1
        final_residual = 0.0
        for node_index in range(node_count):
            old_value = currentness[node_index]

            def gradient(value: float) -> float:
                total = current_prior_weight * (value - 1.0)
                for source_belief, weight in superseding_factors[node_index]:
                    violation = source_belief + value - 1.0
                    if violation > 0.0:
                        total += weight * violation
                for premise_index, weight in prerequisites[node_index]:
                    violation = value - currentness[premise_index]
                    if violation > 0.0:
                        total += weight * violation
                return total

            if gradient(0.0) >= 0.0:
                new_value = 0.0
            elif gradient(1.0) <= 0.0:
                new_value = 1.0
            else:
                low = 0.0
                high = 1.0
                for _inner in range(64):
                    midpoint = 0.5 * (low + high)
                    if gradient(midpoint) > 0.0:
                        high = midpoint
                    else:
                        low = midpoint
                    if high - low <= convergence_eps:
                        break
                new_value = _clip01(0.5 * (low + high))
            if prerequisites[node_index]:
                new_value = min(
                    new_value,
                    min(currentness[premise_index] for premise_index, _ in prerequisites[node_index]),
                )
            currentness[node_index] = new_value
            final_residual = max(final_residual, abs(new_value - old_value))

        if final_residual <= convergence_eps:
            converged = True
            break

    return currentness, iterations_used, final_residual, converged


def _run_single_activity_inference(
    graph: Dict[str, Any],
    *,
    max_iters: int = 200,
    convergence_eps: float = 1e-5,
    propagation_strength: float = 1.0,
    prior_weight: float = 1.0,
    support_weight: float = 1.0,
    conflict_weight: float = 0.8,
    dependency_weight: float = 12.0,
    supersede_weight: float = 8.0,
) -> Dict[str, Any]:
    """Single-score control: all relations constrain one active score."""
    nodes = [dict(node) for node in (graph.get("nodes") or [])]
    edges = graph.get("edges") or []
    if not nodes:
        return {"nodes": [], "trace": {"model": "single_activity", "iterations": 0, "converged": True}}

    index = {str(node.get("node_id")): i for i, node in enumerate(nodes)}
    active = [_clip01(_initial_belief(node)) for node in nodes]
    # A single score still needs a recency prior to break the symmetry of a
    # supersession pair; it does not introduce a separate currentness variable.
    priors = [
        _clip01(value + 0.08 * max(0, _int_or_none(node.get("session_index")) or 0))
        for node, value in zip(nodes, active)
    ]
    active = list(priors)
    relation_weights = {
        "supports": max(0.0, support_weight),
        "contradicts": max(0.0, conflict_weight),
        "depends_on": max(0.0, dependency_weight),
        "supersedes": max(0.0, supersede_weight),
    }
    prepared = []
    for edge in edges:
        src = index.get(str(edge.get("src_node_id") or ""))
        dst = index.get(str(edge.get("dst_node_id") or ""))
        relation = _canonical_relation(edge.get("relation_type"))
        if src is None or dst is None or relation not in relation_weights:
            continue
        weight = max(0.0, propagation_strength) * relation_weights[relation] * _clip01(_safe_float(edge.get("confidence"), 0.6))
        if weight > 0:
            prepared.append((relation, src, dst, weight))

    iterations = 0
    max_delta = 0.0
    step = 0.2 / max(1.0, max(relation_weights.values()))
    for iterations in range(1, max(1, int(max_iters)) + 1):
        gradient = [prior_weight * (value - prior) for value, prior in zip(active, priors)]
        for relation, src, dst, weight in prepared:
            if relation == "supports" or relation == "depends_on":
                violation = active[src] - active[dst]
                if violation > 0:
                    delta = weight * violation
                    gradient[src] += delta
                    gradient[dst] -= delta
            elif relation == "contradicts" or relation == "supersedes":
                violation = active[src] + active[dst] - 1.0
                if violation > 0:
                    delta = weight * violation
                    gradient[src] += delta
                    gradient[dst] += delta
        updated = [_clip01(value - step * grad) for value, grad in zip(active, gradient)]
        max_delta = max(abs(a - b) for a, b in zip(updated, active)) if active else 0.0
        active = updated
        if max_delta <= convergence_eps:
            break

    for node, value, prior in zip(nodes, active, priors):
        node["state_prob_active"] = round(value, 4)
        node["state_prob_inactive"] = round(1.0 - value, 4)
        node["state_truth_prob"] = round(value, 4)
        node["state_current_prob"] = round(value, 4)
        node["belief_score"] = round((value - 0.5) * 2.0, 4)
        node["state_delta"] = round(value - prior, 4)
        node["state_valid"] = value >= 0.5
    return {
        "nodes": nodes,
        "trace": {"model": "single_activity", "iterations": iterations, "converged": max_delta <= convergence_eps, "max_delta": max_delta},
        "state_delta_summary": {"changed_nodes": sum(abs(node.get("state_delta", 0.0)) > 1e-9 for node in nodes), "mean_abs_delta": sum(abs(node.get("state_delta", 0.0)) for node in nodes) / max(1, len(nodes))},
        "changed_nodes_topk": [],
    }


def _run_simple_invalidation(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Hard baseline: superseded premises invalidate dependent descendants."""
    nodes = [dict(node) for node in (graph.get("nodes") or [])]
    edges = graph.get("edges") or []
    node_ids = {str(node.get("node_id")) for node in nodes}
    invalidated = {
        str(edge.get("dst_node_id"))
        for edge in edges
        if edge.get("relation_type") == "supersedes"
        and str(edge.get("dst_node_id") or "") in node_ids
    }
    changed = True
    while changed:
        changed = False
        for edge in edges:
            if edge.get("relation_type") != "depends_on":
                continue
            dependent = str(edge.get("src_node_id") or "")
            premise = str(edge.get("dst_node_id") or "")
            if premise in invalidated and dependent not in invalidated:
                invalidated.add(dependent)
                changed = True
    for node in nodes:
        node_id = str(node.get("node_id") or "")
        active = 0.0 if node_id in invalidated else 1.0
        node["state_prob_active"] = active
        node["state_prob_inactive"] = 1.0 - active
        node["state_truth_prob"] = active
        node["state_current_prob"] = active
        node["state_valid"] = active >= 0.5
        node["state_delta"] = 0.0
    return {
        "nodes": nodes,
        "trace": {"model": "simple_invalidation", "iterations": 1, "converged": True, "invalidated_nodes": len(invalidated)},
        "state_delta_summary": {"changed_nodes": len(invalidated), "mean_abs_delta": 0.0},
        "changed_nodes_topk": [],
    }


def run_hlmrf_inference(
    graph: Dict[str, Any],
    *,
    max_iters: int = 200,
    convergence_eps: float = 1e-5,
    propagation_strength: float = 1.0,
    prior_weight: float = 1.0,
    current_prior_weight: float = 1.0,
    support_weight: float = 1.0,
    conflict_weight: float = 0.8,
    causal_weight: float = 0.35,
    dependency_weight: Optional[float] = None,
    supersede_weight: float = 8.0,
    changed_top_k: int = 12,
    warm_start_states: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    nodes = [dict(n) for n in (graph.get("nodes") or [])]
    edges = graph.get("edges") or []
    if not nodes:
        return {
            "nodes": [],
            "trace": {
                "model": "hlmrf_v3_provenance_lineage",
                "iterations": 0,
                "converged": True,
                "max_delta": 0.0,
                "replace_pairs": [],
            },
            "state_delta_summary": {"changed_nodes": 0, "mean_abs_delta": 0.0},
            "changed_nodes_topk": [],
        }

    propagation_strength = max(0.0, _safe_float(propagation_strength, 1.0))
    prior_weight = max(1e-8, _safe_float(prior_weight, 1.0))
    current_prior_weight = max(1e-8, _safe_float(current_prior_weight, 1.0))
    max_iters = max(1, int(max_iters))
    convergence_eps = max(0.0, _safe_float(convergence_eps, 1e-5))
    resolved_dependency_weight = max(
        0.0,
        _safe_float(causal_weight if dependency_weight is None else dependency_weight, 8.0),
    )

    node_index = {
        str(node.get("node_id")): index
        for index, node in enumerate(nodes)
        if node.get("node_id")
    }
    priors = [_initial_belief(node) for node in nodes]
    warm_start_states = warm_start_states or {}
    beliefs = []
    initial_currentness = []
    warm_started_nodes = 0
    for index, node in enumerate(nodes):
        state = warm_start_states.get(str(node.get("node_id") or "")) or {}
        if state:
            warm_started_nodes += 1
        beliefs.append(_clip01(_safe_float(state.get("state_truth_prob"), priors[index])))
        initial_currentness.append(
            _clip01(_safe_float(state.get("state_current_prob"), 1.0))
        )
    currentness = list(initial_currentness)
    prepared_edges, relation_counts = _prepare_hlmrf_edges(
        edges,
        node_index,
        propagation_strength=propagation_strength,
        support_weight=support_weight,
        conflict_weight=conflict_weight,
        causal_weight=causal_weight,
        dependency_weight=resolved_dependency_weight,
        supersede_weight=supersede_weight,
    )

    belief_incident = [prior_weight] * len(nodes)
    supersede_pairs = []
    for relation, src_index, dst_index, weight in prepared_edges:
        if relation in {"supports", "contradicts"}:
            belief_incident[src_index] += 2.0 * weight
            belief_incident[dst_index] += 2.0 * weight
        elif relation == "supersedes":
            supersede_pairs.append((src_index, dst_index))

    lipschitz_bound = max(max(belief_incident), 1e-8)
    step_size = 0.95 / lipschitz_bound
    initial_objective, _, _, initial_breakdown = _hlmrf_objective_gradient(
        beliefs,
        currentness,
        priors,
        prepared_edges,
        prior_weight=prior_weight,
        current_prior_weight=current_prior_weight,
        supersede_source_beliefs=beliefs,
        with_gradient=False,
    )
    objective, belief_gradient, _, _ = _hlmrf_objective_gradient(
        beliefs,
        currentness,
        priors,
        prepared_edges,
        prior_weight=prior_weight,
        current_prior_weight=current_prior_weight,
        supersede_source_beliefs=None,
        with_gradient=True,
    )
    converged = False
    final_residual = 0.0
    max_step_delta = 0.0
    belief_iterations = 0

    for _ in range(max_iters):
        belief_iterations += 1
        trial_step = step_size
        next_beliefs = beliefs
        next_objective = objective
        for _attempt in range(20):
            next_beliefs = [
                _clip01(value - trial_step * belief_gradient[index])
                for index, value in enumerate(beliefs)
            ]
            next_objective, _, _, _ = _hlmrf_objective_gradient(
                next_beliefs,
                currentness,
                priors,
                prepared_edges,
                prior_weight=prior_weight,
                current_prior_weight=current_prior_weight,
                supersede_source_beliefs=None,
                with_gradient=False,
            )
            if next_objective <= objective + 1e-12:
                break
            trial_step *= 0.5

        final_residual = max(abs(next_beliefs[index] - beliefs[index]) for index in range(len(nodes)))
        max_step_delta = max(max_step_delta, final_residual)
        beliefs = next_beliefs
        objective = next_objective
        step_size = trial_step
        if final_residual <= convergence_eps:
            converged = True
            break
        objective, belief_gradient, _, _ = _hlmrf_objective_gradient(
            beliefs,
            currentness,
            priors,
            prepared_edges,
            prior_weight=prior_weight,
            current_prior_weight=current_prior_weight,
            supersede_source_beliefs=None,
            with_gradient=True,
        )

    currentness, current_iterations, current_residual, current_converged = _solve_hlmrf_currentness(
        len(nodes),
        beliefs,
        prepared_edges,
        current_prior_weight=current_prior_weight,
        max_iters=max_iters,
        convergence_eps=convergence_eps,
        initial_currentness=initial_currentness,
    )
    converged = converged and current_converged
    final_residual = max(final_residual, current_residual)
    max_step_delta = max(
        max_step_delta,
        max((1.0 - value for value in currentness), default=0.0),
    )

    final_objective, _, _, final_breakdown = _hlmrf_objective_gradient(
        beliefs,
        currentness,
        priors,
        prepared_edges,
        prior_weight=prior_weight,
        current_prior_weight=current_prior_weight,
        supersede_source_beliefs=beliefs,
        with_gradient=False,
    )

    deltas = []
    for index, node in enumerate(nodes):
        truth_probability = beliefs[index]
        current_probability = currentness[index]
        active_probability = truth_probability * current_probability
        before = priors[index]
        delta = active_probability - before
        node["state_truth_prob"] = round(truth_probability, 4)
        node["state_current_prob"] = round(current_probability, 4)
        node["state_prob_active"] = round(active_probability, 4)
        node["state_prob_inactive"] = round(1.0 - active_probability, 4)
        node["belief_score"] = round((active_probability - 0.5) * 2.0, 4)
        node["state_delta"] = round(delta, 4)
        node["state_valid"] = current_probability >= 0.5
        deltas.append((node["node_id"], abs(delta), delta))

    replace_pairs = []
    seen_replacements = set()
    for src_index, dst_index in supersede_pairs:
        if beliefs[src_index] < 0.5 or currentness[dst_index] >= 0.5:
            continue
        pair = (nodes[dst_index]["node_id"], nodes[src_index]["node_id"])
        if pair not in seen_replacements:
            seen_replacements.add(pair)
            replace_pairs.append(pair)

    deltas_sorted = sorted(deltas, key=lambda x: x[1], reverse=True)
    changed = [x for x in deltas_sorted if x[1] > 1e-6]
    changed_nodes_topk = []
    for nid, abs_d, d in changed[: max(1, int(changed_top_k))]:
        changed_nodes_topk.append({"node_id": nid, "delta": round(d, 4), "abs_delta": round(abs_d, 4)})

    mean_abs_delta = sum(x[1] for x in deltas) / len(deltas) if deltas else 0.0
    return {
        "nodes": nodes,
        "trace": {
            "model": "hlmrf_v3_provenance_lineage",
            "solver": "projected_gradient+hard_lineage_projection",
            "warm_start": bool(warm_started_nodes),
            "warm_started_nodes": warm_started_nodes,
            "iterations": max(belief_iterations, current_iterations),
            "belief_iterations": belief_iterations,
            "current_iterations": current_iterations,
            "max_iterations": max_iters,
            "propagation_strength": propagation_strength,
            "weights": {
                "prior": prior_weight,
                "current_prior": current_prior_weight,
                "supports": support_weight,
                "contradicts": conflict_weight,
                "depends_on": resolved_dependency_weight,
                "supersedes": supersede_weight,
            },
            "relation_counts": relation_counts,
            "converged": converged,
            "max_delta": round(final_residual, 8),
            "max_step_delta": round(max_step_delta, 8),
            "step_size": round(step_size, 10),
            "objective_initial": round(initial_objective, 8),
            "objective_final": round(final_objective, 8),
            "objective_initial_breakdown": {
                key: round(value, 8) for key, value in initial_breakdown.items()
            },
            "objective_final_breakdown": {
                key: round(value, 8) for key, value in final_breakdown.items()
            },
            "replace_pairs": replace_pairs,
        },
        "state_delta_summary": {
            "changed_nodes": len(changed),
            "mean_abs_delta": round(mean_abs_delta, 6),
        },
        "changed_nodes_topk": changed_nodes_topk,
    }


def run_probabilistic_propagation(
    graph: Dict[str, Any],
    *,
    max_iters: int = 200,
    convergence_eps: float = 1e-5,
    learning_rate: float = 0.18,
    propagation_strength: float = 1.0,
    damping: float = 0.15,
    hop_decay_gamma: float = 0.92,
    time_decay_lambda: float = 0.03,
    prior_weight: float = 1.0,
    current_prior_weight: float = 1.0,
    support_weight: float = 1.0,
    conflict_weight: float = 0.8,
    causal_weight: float = 0.35,
    dependency_weight: Optional[float] = None,
    supersede_weight: float = 8.0,
    changed_top_k: int = 12,
) -> Dict[str, Any]:
    result = run_hlmrf_inference(
        graph,
        max_iters=max_iters,
        convergence_eps=convergence_eps,
        propagation_strength=propagation_strength,
        prior_weight=prior_weight,
        current_prior_weight=current_prior_weight,
        support_weight=support_weight,
        conflict_weight=conflict_weight,
        causal_weight=causal_weight,
        dependency_weight=dependency_weight,
        supersede_weight=supersede_weight,
        changed_top_k=changed_top_k,
    )
    trace = result.get("trace") or {}
    trace["legacy_parameters_ignored"] = {
        "learning_rate": learning_rate,
        "damping": damping,
        "hop_decay_gamma": hop_decay_gamma,
        "time_decay_lambda": time_decay_lambda,
    }
    return result


def run_causal_bool_propagation(
    graph: Dict[str, Any],
    *,
    changed_top_k: int = 12,
    causal_conf_threshold: float = 0.7,
) -> Dict[str, Any]:
    """
    Dependency-Bool propagation:
    - keep only depends_on edges above threshold
    - boolean state (True/False): True=active/credible, False=invalidated
    - dependency invalidation: D depends_on A, so if A is False, D becomes False
    - local replacement: for same (subject,predicate), older conflicting nodes become False
    """
    nodes = [dict(n) for n in (graph.get("nodes") or [])]
    edges = graph.get("edges") or []
    if not nodes:
        return {
            "nodes": [],
            "trace": {"iterations": 0, "converged": True, "max_delta": 0.0},
            "state_delta_summary": {"changed_nodes": 0, "mean_abs_delta": 0.0},
            "changed_nodes_topk": [],
        }

    max_session_by_scope: Dict[str, int] = {}
    for n in nodes:
        sidx = n.get("session_index")
        if isinstance(sidx, int):
            scope = _scope_key(n)
            max_session_by_scope[scope] = max(sidx, max_session_by_scope.get(scope, sidx))

    states: Dict[str, bool] = {}
    initial: Dict[str, bool] = {}

    # Initialize boolean state from confidence and source_type.
    for n in nodes:
        nid = n.get("node_id")
        if not nid:
            continue
        conf = _safe_float(n.get("confidence"), 0.6)
        st = conf >= 0.55
        if str(n.get("source_type") or "").lower() == "internal":
            st = conf >= 0.62
        scope_max_session = max_session_by_scope.get(_scope_key(n))
        if scope_max_session is not None and n.get("session_index") == scope_max_session:
            st = True
        states[nid] = st
        initial[nid] = st

    # Local replacement: newer conflicting claim invalidates older one.
    replace_pairs = []
    latest = [
        n
        for n in nodes
        if n.get("node_id")
        and max_session_by_scope.get(_scope_key(n)) is not None
        and n.get("session_index") == max_session_by_scope[_scope_key(n)]
    ]
    nodes_by_scope_subject_pred: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        subject, predicate = _subject_pred_key(node)
        nodes_by_scope_subject_pred[(_scope_key(node), subject, predicate)].append(node)
    for ln in latest:
        lnid = ln["node_id"]
        lsp = _subject_pred_key(ln)
        lobj = _norm(ln.get("object"))
        lneg = bool(ln.get("negated", False))
        states[lnid] = True
        scope_max_session = max_session_by_scope.get(_scope_key(ln))
        for n in nodes_by_scope_subject_pred.get((_scope_key(ln), lsp[0], lsp[1]), []):
            nid = n.get("node_id")
            if not nid or nid == lnid:
                continue
            older = True
            if isinstance(n.get("session_index"), int) and scope_max_session is not None:
                older = n["session_index"] < scope_max_session
            if not older:
                continue
            nobj = _norm(n.get("object"))
            nneg = bool(n.get("negated", False))
            if (nobj and lobj and nobj != lobj) or (nneg != lneg):
                if states.get(nid, True):
                    states[nid] = False
                    replace_pairs.append((nid, lnid))

    dependency_edges = []
    dependents_by_premise: Dict[str, List[str]] = {}
    for e in edges:
        rel = _canonical_relation(e.get("relation_type"))
        conf = _safe_float(e.get("confidence"), 0.0)
        if rel != "depends_on" or conf < causal_conf_threshold:
            continue
        dependent = e.get("src_node_id")
        premise = e.get("dst_node_id")
        if dependent not in states or premise not in states:
            continue
        dependency_edges.append(e)
        dependents_by_premise.setdefault(premise, []).append(dependent)

    # Dependency invalidation closure: stale premises invalidate their dependents.
    queue = [nid for nid, st in states.items() if not st]
    visited = set(queue)
    invalidation_steps = 0
    while queue:
        cur = queue.pop(0)
        for nxt in dependents_by_premise.get(cur, []):
            if states.get(nxt, True):
                states[nxt] = False
                invalidation_steps += 1
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    # Emit continuous-compatible fields plus bool state.
    deltas = []
    for n in nodes:
        nid = n.get("node_id")
        if not nid:
            continue
        before_b = initial.get(nid, True)
        after_b = states.get(nid, True)
        before = 1.0 if before_b else 0.0
        after = 1.0 if after_b else 0.0
        delta = after - before
        n["state_valid"] = bool(after_b)
        n["state_prob_active"] = round(after, 4)
        n["state_prob_inactive"] = round(1.0 - after, 4)
        n["belief_score"] = round((after - 0.5) * 2.0, 4)
        n["state_delta"] = round(delta, 4)
        deltas.append((nid, abs(delta), delta))

    changed = sorted([x for x in deltas if x[1] > 1e-9], key=lambda x: x[1], reverse=True)
    changed_nodes_topk = [
        {"node_id": nid, "delta": round(d, 4), "abs_delta": round(abs_d, 4)}
        for nid, abs_d, d in changed[: max(1, int(changed_top_k))]
    ]
    mean_abs_delta = sum(x[1] for x in deltas) / len(deltas) if deltas else 0.0

    return {
        "nodes": nodes,
        "trace": {
            "iterations": 1,
            "converged": True,
            "max_delta": 1.0 if changed else 0.0,
            "replace_pairs": replace_pairs,
            "dependency_edges_used": len(dependency_edges),
            "forward_invalidation_steps": invalidation_steps,
            "mode": "causal_bool",
        },
        "state_delta_summary": {
            "changed_nodes": len(changed),
            "mean_abs_delta": round(mean_abs_delta, 6),
            "mode": "causal_bool",
        },
        "changed_nodes_topk": changed_nodes_topk,
    }
