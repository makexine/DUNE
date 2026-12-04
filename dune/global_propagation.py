from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from .proposition_parser import extract_from_memory_records
except Exception:
    extract_from_memory_records = None

from .state_graph import (
    EDGE_RULE_VERSION,
    build_state_graph,
    run_causal_bool_propagation,
    run_hlmrf_inference,
    _run_simple_invalidation,
    _run_single_activity_inference,
)
from .runtime_policy import RUNTIME_METADATA_POLICY, assert_runtime_blind, sanitize_runtime_metadata


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？;；])\s+|[\n]+")
RETRIEVAL_FILTER_VERSION = "sentence_tms_v9_historical_operand"
SNAPSHOT_SCHEMA_VERSION = 6
NODE_ID_VERSION = "sample_stable_v1"
GRAPH_BUILD_VERSION = "incremental_g2_v1"


def _stable_id(*parts: Any) -> str:
    raw = "||".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()

def _runtime_sample_id(item: Dict[str, Any]) -> str:
    explicit_value = (item or {}).get("sample_id")
    explicit = str(explicit_value).strip() if explicit_value is not None else ""
    if explicit:
        return explicit
    conversation = (item or {}).get("conversation") or {}
    runtime_payload: Dict[str, Any] = {
        "speaker_a": conversation.get("speaker_a"),
        "speaker_b": conversation.get("speaker_b"),
    }
    for key in sorted(conversation):
        if not str(key).startswith("session_"):
            continue
        value = conversation.get(key)
        if isinstance(value, list):
            runtime_payload[key] = [
                {
                    "speaker": (turn or {}).get("speaker"),
                    "text": (turn or {}).get("text"),
                }
                for turn in value
                if isinstance(turn, dict)
            ]
        elif str(key).endswith("_date_time"):
            runtime_payload[key] = value
    payload = json.dumps(runtime_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "anon_" + _stable_id(payload)


def _normalize_id_list(value: Any) -> List[str]:
    if isinstance(value, (str, bytes, bytearray)):
        return []
    try:
        items = list(value or [])
    except TypeError:
        return []
    normalized = []
    seen = set()
    for item in items:
        item_id = str(item or "").strip()
        if not item_id or item_id in seen:
            continue
        seen.add(item_id)
        normalized.append(item_id)
    return normalized


def _extract_json_object(value: Any) -> Optional[Dict[str, Any]]:
    text = str(value or "").strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.IGNORECASE)
    if match:
        text = match.group(1)
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _tokens(value: Any) -> List[str]:
    return [token.lower() for token in TOKEN_RE.findall(str(value or "")) if token.strip()]


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _parse_timestamp(value: Any) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in (
        "%Y/%m/%d (%a) %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class GlobalPropagationStore:
    """Versioned, read-only-at-query-time state snapshots."""

    def __init__(self, root: str | Path, dataset_key: str, mode: str, round_id: int):
        self.base_root = Path(root).expanduser().resolve()
        self.dataset_key = str(dataset_key or "dataset").strip()
        self.mode = str(mode or "derived").strip().lower()
        self.round_id = int(round_id)
        self.root = self.base_root / self.dataset_key / self.mode / f"round_{self.round_id}"
        self.records_path = self.root / "records.jsonl"
        self.nodes_path = self.root / "nodes.jsonl"
        self.edges_path = self.root / "edges.jsonl"
        self.components_path = self.root / "components.jsonl"
        self.meta_path = self.root / "meta.json"

    @staticmethod
    def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def exists(self) -> bool:
        return all(
            path.exists()
            for path in (
                self.records_path,
                self.nodes_path,
                self.edges_path,
                self.components_path,
                self.meta_path,
            )
        )

    def write(self, *, records, nodes, edges, components, meta) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_write_jsonl(self.records_path, records)
        _atomic_write_jsonl(self.nodes_path, nodes)
        _atomic_write_jsonl(self.edges_path, edges)
        _atomic_write_jsonl(self.components_path, components)
        complete_meta = dict(meta)
        complete_meta["complete"] = True
        _atomic_write_json(self.meta_path, complete_meta)

    def load(self) -> Dict[str, Any]:
        if not self.exists():
            raise FileNotFoundError(f"Global propagation snapshot is incomplete: {self.root}")
        with self.meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if not meta.get("complete"):
            raise RuntimeError(f"Global propagation snapshot is not marked complete: {self.root}")
        return {
            "records": self._read_jsonl(self.records_path),
            "nodes": self._read_jsonl(self.nodes_path),
            "edges": self._read_jsonl(self.edges_path),
            "components": self._read_jsonl(self.components_path),
            "meta": meta,
        }

    def clear(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)


class GlobalPropagationBuilder:
    """
    Build one corpus-level state graph snapshot before any question is retrieved.

    The builder reads only conversation turns and, for round 2, actual round-1
    model responses. It never reads dataset QA answers or other gold fields.
    """

    def __init__(
        self,
        *,
        dataset_key: str,
        output_root: str | Path,
        mode: str = "derived",
        propagation_mode: str = "hlmrf",
        edge_mode: str = "rules",
        edge_threshold: float = 0.6,
        strength: float = 1.0,
        speed: float = 0.18,
        max_iters: int = 200,
        convergence_eps: float = 1e-5,
        damping: float = 0.15,
        hop_decay: float = 0.92,
        time_decay: float = 0.03,
        prior_weight: float = 1.0,
        current_prior_weight: float = 1.0,
        support_weight: float = 1.0,
        conflict_weight: float = 0.8,
        causal_weight: float = 0.35,
        dependency_weight: Optional[float] = None,
        supersede_weight: float = 8.0,
        edge_scope: str = "sample",
        cross_sample_max_neighbors: int = 2,
        parser_model: str = "en_core_web_sm",
        max_nodes: int = 0,
    ):
        self.dataset_key = str(dataset_key or "dataset").strip()
        self.output_root = Path(output_root).expanduser().resolve()
        self.mode = str(mode or "derived").strip().lower()
        self.propagation_mode = str(propagation_mode or "full").strip().lower()
        self.edge_mode = str(edge_mode or "rules").strip().lower()
        self.edge_threshold = float(edge_threshold)
        self.strength = max(0.0, float(strength))
        self.speed = max(0.0, min(1.0, float(speed)))
        self.max_iters = max(1, int(max_iters))
        self.convergence_eps = max(0.0, float(convergence_eps))
        self.damping = max(0.0, min(1.0, float(damping)))
        self.hop_decay = max(0.0, float(hop_decay))
        self.time_decay = max(0.0, float(time_decay))
        self.prior_weight = max(1e-8, float(prior_weight))
        self.current_prior_weight = max(1e-8, float(current_prior_weight))
        self.support_weight = max(0.0, float(support_weight))
        self.conflict_weight = max(0.0, float(conflict_weight))
        resolved_dependency_weight = causal_weight if dependency_weight is None else dependency_weight
        self.dependency_weight = max(0.0, float(resolved_dependency_weight))
        self.supersede_weight = max(0.0, float(supersede_weight))
        self.edge_scope = str(edge_scope or "sample").strip().lower()
        if self.edge_scope not in {"sample", "entity"}:
            raise ValueError("edge_scope must be 'sample' or 'entity'")
        self.cross_sample_max_neighbors = max(0, int(cross_sample_max_neighbors))
        self.parser_model = str(parser_model or "en_core_web_sm").strip()
        self.max_nodes = max(0, int(max_nodes))

    def _load_dataset(self, dataset_path: str | Path) -> List[Dict[str, Any]]:
        with Path(dataset_path).expanduser().resolve().open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError("Global propagation corpus must be a JSON list")
        return data

    def _load_writebacks(self, paths: Sequence[str | Path]) -> Dict[int, List[Dict[str, Any]]]:
        by_index: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for raw_path in paths:
            path = Path(raw_path).expanduser().resolve()
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise ValueError(f"Round-1 result must be indexed JSON: {path}")
            for raw_index, raw_rows in payload.items():
                rows = raw_rows if isinstance(raw_rows, list) else [raw_rows]
                for row_offset, row in enumerate(rows):
                    if not isinstance(row, dict):
                        raise ValueError(
                            f"Round-1 result row must be an object: path={path} "
                            f"bucket={raw_index} row={row_offset}"
                        )
                    if row.get("eval_round") not in {1, "1"}:
                        raise ValueError(
                            f"Round-1 writeback input contains eval_round={row.get('eval_round')!r}: "
                            f"path={path} bucket={raw_index} row={row_offset}"
                        )
                    row_mode = str(row.get("memory_mode") or self.mode).strip().lower()
                    if row_mode != self.mode:
                        raise ValueError(
                            f"Round-1 writeback mode mismatch: expected={self.mode} actual={row_mode} "
                            f"path={path} bucket={raw_index} row={row_offset}"
                        )
                    if "model_response" not in row:
                        raise ValueError(
                            "Round-1 writeback input must be a raw result containing model_response; "
                            f"evaluation outputs are not accepted: path={path} bucket={raw_index} row={row_offset}"
                        )
                    raw_response = row.get("model_response")
                    parsed_response = _extract_json_object(raw_response)
                    response = _normalize_text(
                        (parsed_response or {}).get("final_answer") or raw_response
                    )
                    question = _normalize_text(row.get("question"))
                    if not question or not response:
                        raise ValueError(
                            f"Round-1 result has an empty question/model_response: "
                            f"path={path} bucket={raw_index} row={row_offset}"
                        )
                    index_value = row.get("batch_global_index", raw_index)
                    try:
                        index = int(index_value)
                    except Exception as exc:
                        raise ValueError(
                            f"Round-1 result has an invalid corpus index {index_value!r}: "
                            f"path={path} bucket={raw_index} row={row_offset}"
                        ) from exc
                    parsed_used_node_ids = _normalize_id_list(
                        (parsed_response or {}).get("used_proposition_node_ids")
                    )
                    row_used_node_ids = _normalize_id_list(row.get("used_proposition_node_ids"))
                    used_node_ids = parsed_used_node_ids or row_used_node_ids
                    visible_node_ids = _normalize_id_list(row.get("visible_proposition_node_ids"))
                    rejected_node_ids = []
                    if visible_node_ids:
                        visible_node_id_set = set(visible_node_ids)
                        rejected_node_ids = [
                            node_id for node_id in used_node_ids if node_id not in visible_node_id_set
                        ]
                        used_node_ids = [
                            node_id for node_id in used_node_ids if node_id in visible_node_id_set
                        ]
                    provenance_source = (
                        "model_proposition_ids"
                        if parsed_used_node_ids
                        else str(row.get("provenance_source") or "").strip()
                    )
                    if used_node_ids and not provenance_source:
                        provenance_source = "model_proposition_ids"
                    if not used_node_ids:
                        provenance_source = "missing"
                    by_index[index].append(
                        {
                            "question": question,
                            "response": response,
                            "provenance_node_ids": used_node_ids,
                            "provenance_visible_node_ids": visible_node_ids,
                            "provenance_source": provenance_source,
                            "provenance_validated": bool(used_node_ids) and not rejected_node_ids,
                        }
                    )
        return by_index

    def _session_records(
        self,
        *,
        item: Dict[str, Any],
        corpus_index: int,
        round_id: int,
    ) -> List[Dict[str, Any]]:
        conversation = (item or {}).get("conversation") or {}
        sample_id = _runtime_sample_id(item)
        speaker_a = str(conversation.get("speaker_a") or "speaker_a")
        speaker_b = str(conversation.get("speaker_b") or "speaker_b")
        records: List[Dict[str, Any]] = []
        for session_index in range(1, int(round_id) + 1):
            session_id = f"session_{session_index}"
            timestamp = conversation.get(f"{session_id}_date_time")
            for turn_index, turn in enumerate(conversation.get(session_id) or []):
                text = _normalize_text((turn or {}).get("text"))
                if not text:
                    continue
                speaker = str((turn or {}).get("speaker") or "")
                speaker_slot = "speaker_1" if speaker == speaker_a else "speaker_2" if speaker == speaker_b else "other"
                memory_text = f"{speaker}: {text}" if speaker else text
                memory_id = "mem_" + _stable_id(
                    self.dataset_key,
                    sample_id,
                    session_id,
                    turn_index,
                    memory_text,
                )
                records.append(
                    {
                        "memory_id": memory_id,
                        "memory": memory_text,
                        "sample_id": sample_id,
                        "corpus_index": corpus_index,
                        "speaker": speaker,
                        "speaker_slot": speaker_slot,
                        "timestamp": timestamp,
                        "session_id": session_id,
                        "session_index": session_index,
                        "event_phase": session_id,
                        "event_order": session_index * 1_000_000 + turn_index,
                        "source_type": "external",
                        "metadata": {
                            "dataset_key": self.dataset_key,
                            "sample_id": sample_id,
                            "corpus_index": corpus_index,
                            "speaker": speaker,
                            "speaker_slot": speaker_slot,
                            "timestamp": timestamp,
                            "session_id": session_id,
                            "session_index": session_index,
                            "event_phase": session_id,
                            "event_order": session_index * 1_000_000 + turn_index,
                            "source_type": "external",
                        },
                    }
                )
        return records

    def _writeback_records(
        self,
        *,
        item: Dict[str, Any],
        corpus_index: int,
        writebacks: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        conversation = (item or {}).get("conversation") or {}
        sample_id = _runtime_sample_id(item)
        speaker_b = str(conversation.get("speaker_b") or "assistant")
        timestamp = conversation.get("session_1_date_time")
        records = []
        for row_index, row in enumerate(writebacks or []):
            question = _normalize_text(row.get("question"))
            response = _normalize_text(row.get("response"))
            if not question or not response:
                continue
            memory_text = f"Q: {question}\nA: {response}"
            memory_id = "qa_" + _stable_id(
                self.dataset_key,
                self.mode,
                sample_id,
                row_index,
                question,
                response,
            )
            metadata = {
                "dataset_key": self.dataset_key,
                "sample_id": sample_id,
                "corpus_index": corpus_index,
                "speaker": speaker_b,
                "speaker_slot": "speaker_2",
                "timestamp": timestamp,
                "session_id": "qa_round1",
                "session_index": 1,
                "event_phase": "qa1_writeback",
                "event_order": 1_500_000 + row_index,
                "source_type": "qa_writeback",
                "qa_question": question,
                "response_channel": "model_response",
                "memory_mode": self.mode,
                "provenance_node_ids": _normalize_id_list(row.get("provenance_node_ids")),
                "provenance_visible_node_ids": _normalize_id_list(
                    row.get("provenance_visible_node_ids")
                ),
                "provenance_source": str(row.get("provenance_source") or "missing"),
                "provenance_validated": bool(row.get("provenance_validated")),
            }
            records.append(
                {
                    "memory_id": memory_id,
                    "memory": memory_text,
                    "sample_id": sample_id,
                    "corpus_index": corpus_index,
                    "speaker": speaker_b,
                    "speaker_slot": "speaker_2",
                    "timestamp": timestamp,
                    "session_id": "qa_round1",
                    "session_index": 1,
                    "event_phase": "qa1_writeback",
                    "event_order": 1_500_000 + row_index,
                    "source_type": "qa_writeback",
                    "metadata": metadata,
                }
            )
        return records

    def _fallback_nodes(self, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nodes = []
        for record in records:
            text = _normalize_text(record.get("memory"))
            if not text:
                continue
            chunks = [chunk.strip() for chunk in SENTENCE_SPLIT_RE.split(text) if chunk.strip()]
            for sentence_index, sentence in enumerate(chunks or [text]):
                clean = re.sub(r"^(user|assistant)\s*:\s*", "", sentence, flags=re.IGNORECASE).strip()
                words = _tokens(clean)
                subject = " ".join(words[:6])
                predicate = "state"
                lowered = clean.lower()
                for marker, mapped in (
                    ("replaced by", "replace"),
                    ("instead of", "replace"),
                    ("correct", "correct"),
                    ("updated", "update"),
                    ("changed", "change"),
                    ("requires", "require"),
                    ("before", "precedes"),
                    ("after", "follows"),
                    ("because", "cause"),
                    ("therefore", "cause"),
                    ("not ", "negate"),
                ):
                    if marker in lowered:
                        predicate = mapped
                        break
                node_id = "prop_" + _stable_id(record.get("memory_id"), sentence_index, clean)
                metadata = record.get("metadata") or {}
                nodes.append(
                    {
                        "node_id": node_id,
                        "node_type": "proposition",
                        "memory_id": record.get("memory_id"),
                        "sentence_index": sentence_index,
                        "sentence_text": clean,
                        "memory_text": text,
                        "subject": subject,
                        "predicate": predicate,
                        "object": clean,
                        "object_relation": "heuristic",
                        "negated": bool(re.search(r"\b(?:not|no|never|cannot|isn't|wasn't)\b", lowered)),
                        "modality": None,
                        "time_refs": [],
                        "state": "active",
                        "confidence": 0.62 if predicate != "state" else 0.56,
                        "source_type": record.get("source_type"),
                        "timestamp": record.get("timestamp"),
                        "speaker": record.get("speaker"),
                        "session_id": record.get("session_id"),
                        "session_index": record.get("session_index"),
                        "event_phase": record.get("event_phase"),
                        "event_order": record.get("event_order"),
                        "sample_id": record.get("sample_id"),
                        "corpus_index": record.get("corpus_index"),
                        "speaker_slot": record.get("speaker_slot"),
                        "scope_id": f"{self.dataset_key}:{record.get('sample_id')}",
                        "extractor": "global_simple_v1",
                        "metadata": metadata,
                    }
                )
        return self._annotate_qa_parts(nodes)

    @staticmethod
    def _annotate_qa_parts(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_memory: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for node in nodes:
            if node.get("source_type") == "qa_writeback":
                by_memory[str(node.get("memory_id") or "")].append(node)
        for memory_nodes in by_memory.values():
            answer_started = False
            for node in sorted(
                memory_nodes,
                key=lambda value: (
                    int(value.get("sentence_index") or 0),
                    str(value.get("node_id") or ""),
                ),
            ):
                text = str(node.get("sentence_text") or "")
                if re.match(r"^\s*A\s*:", text, re.IGNORECASE):
                    answer_started = True
                node["qa_part"] = "answer" if answer_started else "question"
        return nodes

    def _extract_nodes(self, records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
        raw_nodes: List[Dict[str, Any]] = []
        parser_backend = "simple_fallback"
        if extract_from_memory_records is not None:
            try:
                raw_nodes = extract_from_memory_records(list(records), model_name=self.parser_model) or []
                parser_backend = "spacy"
            except Exception:
                raw_nodes = []
        if not raw_nodes:
            return self._fallback_nodes(records), "simple_fallback"

        record_by_id = {str(record.get("memory_id")): record for record in records}
        nodes = []
        for node in raw_nodes:
            current = dict(node)
            record = record_by_id.get(str(current.get("memory_id"))) or {}
            current["memory_text"] = record.get("memory")
            for key in (
                "sample_id",
                "corpus_index",
                "speaker",
                "speaker_slot",
                "timestamp",
                "session_id",
                "session_index",
                "source_type",
                "event_phase",
                "event_order",
            ):
                if current.get(key) is None:
                    current[key] = record.get(key)
            current["scope_id"] = f"{self.dataset_key}:{current.get('sample_id')}"
            current["metadata"] = record.get("metadata") or {}
            nodes.append(current)
        return self._annotate_qa_parts(nodes), parser_backend

    def _entity_edges(
        self,
        nodes: Sequence[Dict[str, Any]],
        *,
        candidate_node_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        if self.edge_scope != "entity" or self.cross_sample_max_neighbors <= 0:
            return []
        incremental_node_ids = None
        if candidate_node_ids is not None:
            incremental_node_ids = {
                str(node_id).strip()
                for node_id in candidate_node_ids
                if str(node_id).strip()
            }
        buckets: Dict[Tuple[str, str, str, bool], List[Dict[str, Any]]] = defaultdict(list)
        for node in nodes:
            subject = _normalize_text(node.get("subject")).lower()
            predicate = _normalize_text(node.get("predicate")).lower()
            obj = _normalize_text(node.get("object")).lower()
            if len(subject) < 4 or len(predicate) < 2 or not obj:
                continue
            if subject in {"i", "we", "you", "user", "assistant"}:
                continue
            buckets[(subject, predicate, obj, bool(node.get("negated")))].append(node)

        edges = []
        seen = set()
        for bucket in buckets.values():
            ordered = sorted(
                bucket,
                key=lambda node: (
                    _parse_timestamp(node.get("timestamp")) or datetime.min,
                    str(node.get("node_id") or ""),
                ),
            )
            for index, src in enumerate(ordered):
                peers = [node for node in ordered[index + 1 :] if node.get("sample_id") != src.get("sample_id")]
                for dst in peers[: self.cross_sample_max_neighbors]:
                    if incremental_node_ids is not None and not (
                        str(src.get("node_id") or "") in incremental_node_ids
                        or str(dst.get("node_id") or "") in incremental_node_ids
                    ):
                        continue
                    key = (src.get("node_id"), dst.get("node_id"), "supports")
                    if key in seen:
                        continue
                    seen.add(key)
                    edges.append(
                        {
                            "edge_id": "edge_" + _stable_id(*key),
                            "src_node_id": src.get("node_id"),
                            "dst_node_id": dst.get("node_id"),
                            "relation_type": "supports",
                            "confidence": 0.62,
                            "direction": "directed",
                            "source": "global_entity_match",
                            "scope": "dataset",
                            "evidence": {
                                "src_memory_id": src.get("memory_id"),
                                "dst_memory_id": dst.get("memory_id"),
                            },
                        }
                    )
        return edges

    def build(
        self,
        *,
        dataset_path: str | Path,
        round_id: int,
        writeback_result_paths: Sequence[str | Path] = (),
        max_conversations: Optional[int] = None,
        range_start: int = 0,
        range_end: Optional[int] = None,
    ) -> Dict[str, Any]:
        build_started = time.perf_counter()
        round_id = int(round_id)
        if round_id not in {1, 2}:
            raise ValueError("round_id must be 1 or 2")
        dataset_path = Path(dataset_path).expanduser().resolve()
        data = self._load_dataset(dataset_path)
        start = max(0, int(range_start or 0))
        stop = len(data) if range_end is None else min(len(data), int(range_end))
        if max_conversations is not None:
            stop = min(stop, start + max(0, int(max_conversations)))
        selected = data[start:stop]
        writebacks = self._load_writebacks(writeback_result_paths)
        if round_id == 2 and not writebacks:
            raise ValueError("Round-2 global snapshot requires actual round-1 model responses")
        if round_id == 2:
            expected_indices = {
                start + offset
                for offset, item in enumerate(selected)
                if ((item or {}).get("qa") or [])
            }
            missing_indices = sorted(expected_indices - set(writebacks))
            if missing_indices:
                preview = ", ".join(str(index) for index in missing_indices[:10])
                raise ValueError(
                    f"Round-2 global snapshot is missing QA1 model responses for "
                    f"{len(missing_indices)} selected sample(s), e.g. {preview}"
                )

        sample_ids = [_runtime_sample_id(item or {}) for item in selected]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Selected corpus contains duplicate stable sample IDs")

        parent_snapshot: Optional[Dict[str, Any]] = None
        parent_meta: Dict[str, Any] = {}
        parent_snapshot_id: Optional[str] = None
        parent_records_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        parent_nodes_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        parent_edges_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        parent_dataset_edges: List[Dict[str, Any]] = []
        warm_start_states: Dict[str, Dict[str, float]] = {}
        graph_build_mode = "full_initial"

        if round_id == 2:
            parent_store = GlobalPropagationStore(self.output_root, self.dataset_key, self.mode, 1)
            if not parent_store.exists():
                self.build(
                    dataset_path=dataset_path,
                    round_id=1,
                    max_conversations=max_conversations,
                    range_start=range_start,
                    range_end=range_end,
                )
            parent_snapshot = parent_store.load()
            parent_meta = parent_snapshot.get("meta") or {}
            parent_snapshot_id = str(parent_meta.get("snapshot_id") or "") or None
            parent_mismatches = {}
            for key, expected in (
                ("schema_version", SNAPSHOT_SCHEMA_VERSION),
                ("node_id_version", NODE_ID_VERSION),
                ("dataset_key", self.dataset_key),
                ("dataset_path", str(dataset_path)),
                ("range_start", start),
                ("range_end", stop),
                ("edge_scope", self.edge_scope),
                ("edge_rule_version", EDGE_RULE_VERSION),
            ):
                if parent_meta.get(key) != expected:
                    parent_mismatches[key] = {
                        "expected": expected,
                        "actual": parent_meta.get(key),
                    }
            if parent_mismatches:
                raise ValueError(
                    "Round-1 snapshot is incompatible with incremental G2 construction: "
                    f"{parent_mismatches}"
                )
            for record in parent_snapshot.get("records") or []:
                parent_records_by_sample[str(record.get("sample_id") or "")].append(dict(record))
            for node in parent_snapshot.get("nodes") or []:
                current = dict(node)
                node_id = str(current.get("node_id") or "")
                parent_nodes_by_sample[str(current.get("sample_id") or "")].append(current)
                if node_id:
                    warm_start_states[node_id] = {
                        "state_truth_prob": _safe_float(
                            current.get("state_truth_prob"),
                            _safe_float(current.get("confidence"), 0.6),
                        ),
                        "state_current_prob": _safe_float(current.get("state_current_prob"), 1.0),
                    }
            for edge in parent_snapshot.get("edges") or []:
                current = dict(edge)
                sample_id = str(current.get("sample_id") or "")
                if sample_id:
                    parent_edges_by_sample[sample_id].append(current)
                else:
                    parent_dataset_edges.append(current)
            parent_sample_ids = {
                str(component.get("sample_id") or "")
                for component in parent_snapshot.get("components") or []
                if component.get("sample_id") is not None
            }
            if parent_sample_ids != set(sample_ids):
                raise ValueError(
                    "Round-1 snapshot sample set does not match the selected corpus for incremental G2"
                )
            graph_build_mode = "incremental_from_g1"

        all_records: List[Dict[str, Any]] = []
        all_nodes: List[Dict[str, Any]] = []
        all_edges: List[Dict[str, Any]] = []
        all_new_node_ids = set()
        sample_info: Dict[str, Dict[str, Any]] = {}
        parser_counts = Counter(parent_meta.get("parser_counts") or {})

        for offset, item in enumerate(selected):
            corpus_index = start + offset
            sample_id = _runtime_sample_id(item or {})
            conversation = (item or {}).get("conversation") or {}
            if round_id == 1:
                records = self._session_records(item=item, corpus_index=corpus_index, round_id=1)
                inherited_nodes: List[Dict[str, Any]] = []
                inherited_edges: List[Dict[str, Any]] = []
                candidate_node_ids = None
            else:
                session_records = self._session_records(item=item, corpus_index=corpus_index, round_id=2)
                session_2_records = [
                    record for record in session_records if int(record.get("session_index") or 0) == 2
                ]
                writeback_records = self._writeback_records(
                    item=item,
                    corpus_index=corpus_index,
                    writebacks=writebacks.get(corpus_index) or [],
                )
                records = writeback_records + session_2_records
                inherited_nodes = [dict(node) for node in parent_nodes_by_sample.get(sample_id) or []]
                inherited_edges = [dict(edge) for edge in parent_edges_by_sample.get(sample_id) or []]
                if not inherited_nodes:
                    raise ValueError(f"Round-1 snapshot has no nodes for sample_id={sample_id!r}")

            for record in records:
                record["metadata"] = sanitize_runtime_metadata(record.get("metadata"))
            nodes, parser_backend = self._extract_nodes(records)
            for node in nodes:
                node["metadata"] = sanitize_runtime_metadata(node.get("metadata"))
            assert_runtime_blind(records, context=f"global records sample={sample_id}")
            assert_runtime_blind(nodes, context=f"global nodes sample={sample_id}")
            parser_counts[parser_backend] += len(nodes)

            candidate_node_ids = [str(node.get("node_id") or "") for node in nodes]
            combined_nodes = inherited_nodes + nodes
            if self.max_nodes > 0:
                combined_nodes = sorted(
                    combined_nodes,
                    key=lambda node: (
                        int(node.get("session_index") or 0),
                        _safe_float(node.get("confidence"), 0.0),
                    ),
                    reverse=True,
                )[: self.max_nodes]
                retained_node_ids = {
                    str(node.get("node_id") or "") for node in combined_nodes if node.get("node_id")
                }
                candidate_node_ids = [
                    node_id for node_id in candidate_node_ids if node_id in retained_node_ids
                ]
                inherited_edges = [
                    edge
                    for edge in inherited_edges
                    if str(edge.get("src_node_id") or "") in retained_node_ids
                    and str(edge.get("dst_node_id") or "") in retained_node_ids
                ]
            all_new_node_ids.update(node_id for node_id in candidate_node_ids if node_id)

            graph = build_state_graph(
                combined_nodes,
                edge_mode=self.edge_mode,
                llm_labeler=None,
                llm_max_edges=0,
                edge_threshold=self.edge_threshold,
                candidate_node_ids=candidate_node_ids if round_id == 2 else None,
            )
            incremental_edges = graph.get("edges") or []
            for edge in incremental_edges:
                edge["sample_id"] = sample_id
                edge["scope"] = "sample"
            local_edges = []
            seen_edge_keys = set()
            for edge in inherited_edges + incremental_edges:
                edge_key = (
                    str(edge.get("src_node_id") or ""),
                    str(edge.get("dst_node_id") or ""),
                    str(edge.get("relation_type") or ""),
                )
                if not all(edge_key) or edge_key in seen_edge_keys:
                    continue
                seen_edge_keys.add(edge_key)
                local_edges.append(edge)
            assert_runtime_blind(local_edges, context=f"global edges sample={sample_id}")

            combined_records = parent_records_by_sample.get(sample_id, []) + records
            all_records.extend(combined_records)
            all_nodes.extend(graph.get("nodes") or [])
            all_edges.extend(local_edges)
            sample_info[sample_id] = {
                "sample_id": sample_id,
                "corpus_index": corpus_index,
                "speaker_a": conversation.get("speaker_a"),
                "speaker_b": conversation.get("speaker_b"),
                "record_ids": [record.get("memory_id") for record in combined_records],
                "node_ids": [node.get("node_id") for node in graph.get("nodes") or []],
                "local_graph_stats": {
                    **(graph.get("stats") or {}),
                    "inherited_edges": len(inherited_edges),
                    "incremental_edges": len(incremental_edges),
                },
            }

        entity_edges = self._entity_edges(
            all_nodes,
            candidate_node_ids=list(all_new_node_ids) if round_id == 2 else None,
        )
        seen_edge_keys = {
            (
                str(edge.get("src_node_id") or ""),
                str(edge.get("dst_node_id") or ""),
                str(edge.get("relation_type") or ""),
            )
            for edge in all_edges
        }
        for edge in parent_dataset_edges + entity_edges:
            edge_key = (
                str(edge.get("src_node_id") or ""),
                str(edge.get("dst_node_id") or ""),
                str(edge.get("relation_type") or ""),
            )
            if not all(edge_key) or edge_key in seen_edge_keys:
                continue
            seen_edge_keys.add(edge_key)
            all_edges.append(edge)

        historical_operand_node_ids = {
            str(edge.get("dst_node_id") or "")
            for edge in all_edges
            if edge.get("relation_type") == "supersedes"
            and (edge.get("evidence") or {}).get("historical_operand")
        }
        for node in all_nodes:
            node["historical_operand"] = str(node.get("node_id") or "") in historical_operand_node_ids

        all_node_ids = {str(node.get("node_id") or "") for node in all_nodes if node.get("node_id")}
        provenance_node_refs = [
            node_id
            for record in all_records
            if record.get("source_type") == "qa_writeback"
            for node_id in ((record.get("metadata") or {}).get("provenance_node_ids") or [])
        ]
        unresolved_provenance_refs = sorted(
            {str(node_id) for node_id in provenance_node_refs if str(node_id) not in all_node_ids}
        )
        if round_id == 2 and unresolved_provenance_refs:
            preview = ", ".join(unresolved_provenance_refs[:8])
            raise ValueError(
                "Incremental G2 contains unresolved QA1 proposition references; "
                f"rebuild QA1 with {NODE_ID_VERSION}: count={len(unresolved_provenance_refs)} "
                f"examples={preview}"
            )

        assert_runtime_blind(all_records, context="global snapshot records")
        assert_runtime_blind(all_nodes, context="global snapshot nodes")
        assert_runtime_blind(all_edges, context="global snapshot edges")
        graph_edges = list(all_edges)
        if self.propagation_mode == "no_depends_on":
            graph_edges = [
                edge for edge in graph_edges
                if edge.get("relation_type") != "depends_on"
            ]
        graph = {
            "nodes": all_nodes,
            "edges": graph_edges,
            "stats": {
                "nodes": len(all_nodes),
                "edges": len(graph_edges),
                "samples": len(sample_info),
                "edge_scope": self.edge_scope,
            },
        }
        graph_build_seconds = time.perf_counter() - build_started
        inference_config = {
            "model": "hlmrf_v3_provenance_lineage" if self.propagation_mode in {"full", "hlmrf", "no_depends_on"} else self.propagation_mode,
            "mode": "hlmrf" if self.propagation_mode in {"full", "hlmrf", "no_depends_on"} else self.propagation_mode,
            "edge_rule_version": EDGE_RULE_VERSION,
            "retrieval_filter_version": RETRIEVAL_FILTER_VERSION,
            "node_id_version": NODE_ID_VERSION,
            "graph_build_version": GRAPH_BUILD_VERSION,
            "strength": self.strength,
            "prior_weight": self.prior_weight,
            "current_prior_weight": self.current_prior_weight,
            "support_weight": self.support_weight,
            "conflict_weight": self.conflict_weight,
            "dependency_weight": self.dependency_weight,
            "supersede_weight": self.supersede_weight,
            "max_iterations": self.max_iters,
            "convergence_eps": self.convergence_eps,
            "edge_mode": self.edge_mode,
            "edge_threshold": self.edge_threshold,
            "edge_scope": self.edge_scope,
            "cross_sample_max_neighbors": self.cross_sample_max_neighbors,
            "parser_model": self.parser_model,
        }
        inference_config_hash = hashlib.sha256(
            json.dumps(inference_config, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        propagation_started = time.perf_counter()
        if self.propagation_mode == "causal_bool":
            propagated = run_causal_bool_propagation(graph)
        elif self.propagation_mode == "single_activity":
            propagated = _run_single_activity_inference(
                graph,
                max_iters=self.max_iters,
                convergence_eps=self.convergence_eps,
                propagation_strength=self.strength,
                prior_weight=self.prior_weight,
                support_weight=self.support_weight,
                conflict_weight=self.conflict_weight,
                dependency_weight=self.dependency_weight,
                supersede_weight=self.supersede_weight,
            )
        elif self.propagation_mode == "simple_invalidation":
            propagated = _run_simple_invalidation(graph)
        elif self.propagation_mode == "proposition_only":
            propagated = {
                "nodes": [dict(node) for node in all_nodes],
                "trace": {"iterations": 0, "converged": True, "max_delta": 0.0, "replace_pairs": []},
                "state_delta_summary": {"changed_nodes": 0, "mean_abs_delta": 0.0},
                "changed_nodes_topk": [],
            }
            for node in propagated["nodes"]:
                probability = max(0.0, min(1.0, 0.55 + 0.35 * _safe_float(node.get("confidence"), 0.6)))
                node["state_prob_active"] = round(probability, 4)
                node["state_prob_inactive"] = round(1.0 - probability, 4)
                node["belief_score"] = round((probability - 0.5) * 2.0, 4)
                node["state_delta"] = 0.0
        else:
            propagated = run_hlmrf_inference(
                graph,
                max_iters=self.max_iters,
                convergence_eps=self.convergence_eps,
                propagation_strength=self.strength,
                prior_weight=self.prior_weight,
                current_prior_weight=self.current_prior_weight,
                support_weight=self.support_weight,
                conflict_weight=self.conflict_weight,
                dependency_weight=self.dependency_weight,
                supersede_weight=self.supersede_weight,
                changed_top_k=12,
                warm_start_states=warm_start_states if round_id == 2 else None,
            )
        propagation_seconds = time.perf_counter() - propagation_started

        propagated_nodes = propagated.get("nodes") or []
        node_by_id = {str(node.get("node_id")): node for node in propagated_nodes if node.get("node_id")}
        replace_pairs = [tuple(pair) for pair in (propagated.get("trace") or {}).get("replace_pairs") or []]

        edges_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for edge in graph_edges:
            sample_id = str(edge.get("sample_id") or "")
            if sample_id:
                edges_by_sample[sample_id].append(edge)

        components = []
        for sample_id, info in sample_info.items():
            component_nodes = [node_by_id[node_id] for node_id in info["node_ids"] if node_id in node_by_id]
            changed = sorted(
                [node for node in component_nodes if abs(_safe_float(node.get("state_delta"), 0.0)) > 1e-9],
                key=lambda node: abs(_safe_float(node.get("state_delta"), 0.0)),
                reverse=True,
            )
            local_pairs = [
                [old_id, new_id]
                for old_id, new_id in replace_pairs
                if old_id in info["node_ids"] or new_id in info["node_ids"]
            ]
            nodes_by_memory: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for node in component_nodes:
                memory_id = str(node.get("memory_id") or "")
                if memory_id:
                    nodes_by_memory[memory_id].append(node)
            suppressed_memory_ids = sorted(
                memory_id
                for memory_id, memory_nodes in nodes_by_memory.items()
                if memory_nodes
                and (
                    all(node.get("state_valid") is False for node in memory_nodes)
                    or (
                        any(node.get("source_type") == "qa_writeback" for node in memory_nodes)
                        and any(
                            node.get("qa_part") == "answer" and node.get("state_valid") is False
                            for node in memory_nodes
                        )
                    )
                )
            )
            mean_abs_delta = (
                sum(abs(_safe_float(node.get("state_delta"), 0.0)) for node in component_nodes)
                / len(component_nodes)
                if component_nodes
                else 0.0
            )
            components.append(
                {
                    **info,
                    "graph_stats": {
                        "nodes": len(component_nodes),
                        "edges": len(edges_by_sample.get(sample_id) or []),
                        "global_nodes": len(propagated_nodes),
                        "global_edges": len(graph_edges),
                        "edge_scope": self.edge_scope,
                        "propagation_scope": "precomputed_global",
                        "propagation_strength": self.strength,
                        "propagation_model": inference_config["model"],
                        "propagation_weights": {
                            "prior": self.prior_weight,
                            "current_prior": self.current_prior_weight,
                            "supports": self.support_weight,
                            "contradicts": self.conflict_weight,
                            "depends_on": self.dependency_weight,
                            "supersedes": self.supersede_weight,
                        },
                        "propagation_max_iterations": self.max_iters,
                    },
                    "state_delta_summary": {
                        "changed_nodes": len(changed),
                        "mean_abs_delta": round(mean_abs_delta, 6),
                    },
                    "changed_nodes_topk": [
                        {
                            "node_id": node.get("node_id"),
                            "delta": node.get("state_delta"),
                            "abs_delta": round(abs(_safe_float(node.get("state_delta"), 0.0)), 4),
                        }
                        for node in changed[:12]
                    ],
                    "trace_id": "global_" + _stable_id(
                        self.dataset_key,
                        self.mode,
                        round_id,
                        sample_id,
                        self.strength,
                        self.prior_weight,
                        self.current_prior_weight,
                        self.support_weight,
                        self.conflict_weight,
                        self.dependency_weight,
                        self.supersede_weight,
                        self.max_iters,
                        self.convergence_eps,
                        inference_config_hash,
                    ),
                    "suppressed_memory_ids": suppressed_memory_ids,
                    "invalidated_memory_ids": suppressed_memory_ids,
                    "supersession_pairs": local_pairs,
                }
            )

        corpus_digest = hashlib.sha256()
        for record in all_records:
            corpus_digest.update(json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        snapshot_id = "snapshot_" + _stable_id(
            self.dataset_key,
            self.mode,
            round_id,
            parent_snapshot_id,
            corpus_digest.hexdigest(),
            self.strength,
            self.prior_weight,
            self.current_prior_weight,
            self.support_weight,
            self.conflict_weight,
            self.dependency_weight,
            self.supersede_weight,
            self.max_iters,
            self.convergence_eps,
            self.edge_scope,
            inference_config_hash,
        )
        meta = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "dataset_key": self.dataset_key,
            "dataset_path": str(dataset_path),
            "mode": self.mode,
            "round": round_id,
            "visible_session_max": round_id,
            "includes_qa_writeback": round_id == 2,
            "qa_writeback_source": "model_response" if round_id == 2 else None,
            "parent_snapshot_id": parent_snapshot_id,
            "gold_fields_read": False,
            "evaluation_labels_read": False,
            "runtime_metadata_policy": RUNTIME_METADATA_POLICY,
            "build_scope": "entire_selected_corpus",
            "graph_build_mode": graph_build_mode,
            "graph_build_version": GRAPH_BUILD_VERSION,
            "node_id_version": NODE_ID_VERSION,
            "edge_scope": self.edge_scope,
            "edge_rule_version": EDGE_RULE_VERSION,
            "retrieval_filter_version": RETRIEVAL_FILTER_VERSION,
            "range_start": start,
            "range_end": stop,
            "samples": len(sample_info),
            "records": len(all_records),
            "graph_build_seconds": graph_build_seconds,
            "propagation_seconds": propagation_seconds,
            "graph_build_and_propagation_seconds": graph_build_seconds + propagation_seconds,
            "qa_writeback_records": sum(1 for record in all_records if record.get("source_type") == "qa_writeback"),
            "qa_writeback_provenance_records": sum(
                1
                for record in all_records
                if record.get("source_type") == "qa_writeback"
                and (record.get("metadata") or {}).get("provenance_node_ids")
            ),
            "qa_writeback_provenance_node_refs": sum(
                len((record.get("metadata") or {}).get("provenance_node_ids") or [])
                for record in all_records
                if record.get("source_type") == "qa_writeback"
            ),
            "qa_writeback_unresolved_provenance_node_refs": len(unresolved_provenance_refs),
            "inherited_records": sum(len(rows) for rows in parent_records_by_sample.values()),
            "inherited_nodes": sum(len(rows) for rows in parent_nodes_by_sample.values()),
            "inherited_edges": sum(len(rows) for rows in parent_edges_by_sample.values()) + len(parent_dataset_edges),
            "incremental_records": (
                len(all_records) - sum(len(rows) for rows in parent_records_by_sample.values())
            ),
            "incremental_nodes": len(all_new_node_ids),
            "incremental_edges": len(graph_edges) - (
                sum(len(rows) for rows in parent_edges_by_sample.values()) + len(parent_dataset_edges)
            ),
            "nodes": len(propagated_nodes),
            "edges": len(graph_edges),
            "corpus_hash": corpus_digest.hexdigest(),
            "inference_config_hash": inference_config_hash,
            "parser_counts": dict(parser_counts),
            "relation_counts": dict(Counter(edge.get("relation_type") for edge in graph_edges)),
            "propagation": {
                "mode": inference_config["mode"],
                "model": (propagated.get("trace") or {}).get("model"),
                "solver": (propagated.get("trace") or {}).get("solver"),
                "strength": self.strength,
                "weights": {
                    "prior": self.prior_weight,
                    "current_prior": self.current_prior_weight,
                    "supports": self.support_weight,
                    "contradicts": self.conflict_weight,
                    "depends_on": self.dependency_weight,
                    "supersedes": self.supersede_weight,
                },
                "max_iterations": self.max_iters,
                "convergence_eps": self.convergence_eps,
                "iterations_run": (propagated.get("trace") or {}).get("iterations", 0),
                "converged": (propagated.get("trace") or {}).get("converged", False),
                "max_delta": (propagated.get("trace") or {}).get("max_delta", 0.0),
                "objective_initial": (propagated.get("trace") or {}).get("objective_initial"),
                "objective_final": (propagated.get("trace") or {}).get("objective_final"),
                "warm_start": (propagated.get("trace") or {}).get("warm_start", False),
                "warm_started_nodes": (propagated.get("trace") or {}).get("warm_started_nodes", 0),
                "inference_scope": "full_updated_graph",
                "config_hash": inference_config_hash,
                "legacy_parameters_ignored": {
                    "speed": self.speed,
                    "damping": self.damping,
                    "hop_decay": self.hop_decay,
                    "time_decay": self.time_decay,
                },
            },
        }
        store = GlobalPropagationStore(self.output_root, self.dataset_key, self.mode, round_id)
        store.write(records=all_records, nodes=propagated_nodes, edges=graph_edges, components=components, meta=meta)
        return {**meta, "snapshot_path": str(store.root)}


class GlobalPropagationRetriever:
    """Retrieve evidence from a materialized propagated snapshot without propagating at query time."""

    def __init__(self, snapshot: Dict[str, Any]):
        self.meta = snapshot.get("meta") or {}
        self.records = [row for row in snapshot.get("records") or [] if isinstance(row, dict)]
        self.nodes = [row for row in snapshot.get("nodes") or [] if isinstance(row, dict)]
        self.edges = [row for row in snapshot.get("edges") or [] if isinstance(row, dict)]
        self.components = [row for row in snapshot.get("components") or [] if isinstance(row, dict)]
        if (
            self.meta.get("runtime_metadata_policy") != RUNTIME_METADATA_POLICY
            or self.meta.get("evaluation_labels_read") is not False
            or int(self.meta.get("schema_version") or 0) < SNAPSHOT_SCHEMA_VERSION
            or self.meta.get("node_id_version") != NODE_ID_VERSION
        ):
            raise ValueError("Global snapshot is not compatible with provenance-lineage blind evaluation")
        assert_runtime_blind(self.records, context="loaded global snapshot records")
        assert_runtime_blind(self.nodes, context="loaded global snapshot nodes")
        assert_runtime_blind(self.edges, context="loaded global snapshot edges")
        self.records_by_id = {str(row.get("memory_id")): row for row in self.records if row.get("memory_id")}
        self.nodes_by_id = {str(row.get("node_id")): row for row in self.nodes if row.get("node_id")}
        self.nodes_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.nodes_by_memory: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.edges_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.components_by_sample = {}
        for node in self.nodes:
            self.nodes_by_sample[str(node.get("sample_id") or "")].append(node)
            memory_id = str(node.get("memory_id") or "")
            if memory_id:
                self.nodes_by_memory[memory_id].append(node)
        self.stale_qa_writeback_memory_ids = {
            memory_id
            for memory_id, memory_nodes in self.nodes_by_memory.items()
            if (self.records_by_id.get(memory_id) or {}).get("source_type") == "qa_writeback"
            and any(
                node.get("qa_part") == "answer" and node.get("state_valid") is False
                for node in memory_nodes
            )
        }
        self.historical_operand_node_ids = {
            str(node.get("node_id") or "")
            for node in self.nodes
            if node.get("historical_operand")
        }
        self.historical_operand_memory_ids = {
            str(self.nodes_by_id[node_id].get("memory_id") or "")
            for node_id in self.historical_operand_node_ids
            if node_id in self.nodes_by_id and self.nodes_by_id[node_id].get("memory_id")
        }
        for edge in self.edges:
            sample_id = str(edge.get("sample_id") or "")
            if sample_id:
                self.edges_by_sample[sample_id].append(edge)
        self.superseding_node_ids = {
            str(edge.get("src_node_id") or "")
            for edge in self.edges
            if edge.get("relation_type") == "supersedes" and edge.get("src_node_id")
        }
        self.superseding_memory_ids = {
            str(self.nodes_by_id[node_id].get("memory_id") or "")
            for node_id in self.superseding_node_ids
            if node_id in self.nodes_by_id and self.nodes_by_id[node_id].get("memory_id")
        }
        for component in self.components:
            sample_id = str(component.get("sample_id") or "")
            if sample_id:
                self.components_by_sample[sample_id] = component

        self.node_tokens = {}
        document_frequency = Counter()
        for node in self.nodes:
            node_id = str(node.get("node_id") or "")
            text = " ".join(
                str(node.get(key) or "")
                for key in ("sentence_text", "subject", "predicate", "object")
            )
            token_set = set(_tokens(text))
            self.node_tokens[node_id] = token_set
            document_frequency.update(token_set)
        total = max(1, len(self.nodes))
        self.idf = {
            token: math.log((total + 1.0) / (count + 1.0)) + 1.0
            for token, count in document_frequency.items()
        }

    @classmethod
    def from_store(cls, store: GlobalPropagationStore) -> "GlobalPropagationRetriever":
        return cls(store.load())

    def _score_node(self, node: Dict[str, Any], query_tokens: set[str]) -> float:
        node_id = str(node.get("node_id") or "")
        node_tokens = self.node_tokens.get(node_id) or set()
        overlap = query_tokens & node_tokens
        lexical = sum(self.idf.get(token, 1.0) for token in overlap)
        norm = math.sqrt(max(1.0, len(query_tokens)) * max(1.0, len(node_tokens)))
        lexical = lexical / norm
        active = _safe_float(node.get("state_prob_active"), 0.5)
        delta = _safe_float(node.get("state_delta"), 0.0)
        session_index = int(node.get("session_index") or 0)
        memory_id = str(node.get("memory_id") or "")
        stale_qa_writeback = memory_id in self.stale_qa_writeback_memory_ids
        historical_operand = node_id in self.historical_operand_node_ids
        source_bonus = 0.2 if node.get("source_type") == "qa_writeback" and not stale_qa_writeback else 0.0
        update_bonus = 0.55 if node_id in self.superseding_node_ids else 0.0
        if not update_bonus and memory_id in self.superseding_memory_ids:
            update_bonus = 0.3
        mapping_bonus = 1.0 if node.get("stable_mapping") and overlap else 0.0
        current_query = bool(query_tokens & {"current", "latest", "new", "now", "revised", "updated"})
        recency_bonus = (0.12 if current_query else 0.02) * max(0, session_index - 1)
        invalid_penalty = 0.45 if historical_operand else 2.0 if node.get("state_valid") is False else 0.0
        historical_penalty = 0.85 if stale_qa_writeback else 0.0
        historical_operand_bonus = 0.35 if historical_operand else 0.0
        return (
            lexical
            + 0.35 * active
            + 0.12 * max(0.0, delta)
            + recency_bonus
            + source_bonus
            + update_bonus
            + mapping_bonus
            + historical_operand_bonus
            - invalid_penalty
            - historical_penalty
        )

    def _active_memory_text(self, memory_id: str, record: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
        memory_nodes = self.nodes_by_memory.get(memory_id) or []
        invalid_nodes = [node for node in memory_nodes if node.get("state_valid") is False]
        if not invalid_nodes:
            return str(record.get("memory") or ""), {}

        if record.get("source_type") == "qa_writeback" and any(
            node.get("qa_part") == "answer" and node.get("state_valid") is False
            for node in memory_nodes
        ):
            metadata = record.get("metadata") or {}
            question = _normalize_text(metadata.get("qa_question"))
            if not question:
                raw_memory = str(record.get("memory") or "")
                question = _normalize_text(raw_memory.split("\nA:", 1)[0].removeprefix("Q:"))
            historical_text = (
                "Historical QA writeback invalidated by later session evidence. "
                f"Question: {question} " if question else "Historical QA writeback invalidated by later session evidence. "
            )
            historical_text += "The old answer is intentionally hidden; recompute from active session facts."
            return historical_text, {
                "state_filtered": True,
                "invalidated_nodes": len(invalid_nodes),
                "retained_nodes": sum(node.get("state_valid") is not False for node in memory_nodes),
                "qa_writeback_stale": True,
                "historical_only": True,
                "answer_redacted": True,
            }

        retained_nodes = [
            node
            for node in memory_nodes
            if node.get("state_valid") is not False
            or str(node.get("node_id") or "") in self.historical_operand_node_ids
        ]
        retained_nodes.sort(
            key=lambda node: (
                int(node.get("sentence_index") or 0),
                str(node.get("node_id") or ""),
            )
        )
        sentences = []
        seen = set()
        historical_operand_count = 0
        for node in retained_nodes:
            sentence = _normalize_text(node.get("sentence_text"))
            if not sentence or sentence in seen:
                continue
            if node.get("state_valid") is False:
                historical_operand_count += 1
                sentence = f"Historical premise (not current; use only to apply the later update): {sentence}"
            seen.add(sentence)
            sentences.append(sentence)
        if not sentences:
            return None, {
                "state_filtered": True,
                "invalidated_nodes": len(invalid_nodes),
                "retained_nodes": 0,
            }
        speaker = _normalize_text(record.get("speaker"))
        prefix = f"{speaker}: " if speaker else ""
        return prefix + " ".join(sentences), {
            "state_filtered": True,
            "invalidated_nodes": len(invalid_nodes),
            "retained_nodes": len(retained_nodes),
            "historical_operand": historical_operand_count > 0,
            "historical_operand_nodes": historical_operand_count,
        }

    def retrieve(
        self,
        *,
        sample_id: Any,
        question: str,
        top_k_nodes: int = 40,
        top_k_memories: int = 12,
        top_k_edges: int = 20,
    ) -> Dict[str, Any]:
        sample_key = str(sample_id or "").strip()
        candidates = self.nodes_by_sample.get(sample_key) or []
        if not candidates:
            raise KeyError(f"sample_id={sample_key!r} is absent from global propagation snapshot")
        query_tokens = set(_tokens(question))
        ranked = sorted(
            candidates,
            key=lambda node: (
                self._score_node(node, query_tokens),
                int(node.get("session_index") or 0),
                _safe_float(node.get("state_prob_active"), 0.0),
            ),
            reverse=True,
        )
        active_ranked = [node for node in ranked if node.get("state_valid") is not False]
        historical_operand_ranked = [
            node
            for node in ranked
            if node.get("state_valid") is False
            and str(node.get("node_id") or "") in self.historical_operand_node_ids
        ]
        retrievable_ranked = [
            node
            for node in ranked
            if node.get("state_valid") is not False
            or str(node.get("node_id") or "") in self.historical_operand_node_ids
        ]
        node_limit = max(1, int(top_k_nodes))
        selected_nodes = active_ranked[:node_limit]
        if historical_operand_ranked and not any(
            str(node.get("node_id") or "") in self.historical_operand_node_ids
            for node in selected_nodes
        ):
            if len(selected_nodes) >= node_limit:
                selected_nodes[-1] = historical_operand_ranked[0]
            else:
                selected_nodes.append(historical_operand_ranked[0])
        selected_node_ids = {str(node.get("node_id")) for node in selected_nodes if node.get("node_id")}

        memory_scores: Dict[str, float] = {}
        for node in retrievable_ranked:
            memory_id = str(node.get("memory_id") or "")
            if not memory_id:
                continue
            memory_scores[memory_id] = max(memory_scores.get(memory_id, float("-inf")), self._score_node(node, query_tokens))
        ranked_memory_ids = sorted(memory_scores, key=lambda memory_id: memory_scores[memory_id], reverse=True)
        memory_limit = max(1, int(top_k_memories))
        candidate_memories: Dict[str, Dict[str, Any]] = {}
        for memory_id in ranked_memory_ids:
            record = self.records_by_id.get(memory_id)
            if not record:
                continue
            memory_text, state_filter = self._active_memory_text(memory_id, record)
            if not memory_text:
                continue
            metadata = dict(record.get("metadata") or {})
            metadata.update(state_filter)
            candidate_memories[memory_id] = {
                "id": memory_id,
                "memory": memory_text,
                "timestamp": record.get("timestamp"),
                "score": round(memory_scores[memory_id], 4),
                "source_type": record.get("source_type") or "external",
                "channel": (
                    "global_propagated_historical"
                    if metadata.get("qa_writeback_stale") or metadata.get("historical_operand")
                    else "global_propagated"
                ),
                "metadata": metadata,
            }

        ranked_memory_ids = [memory_id for memory_id in ranked_memory_ids if memory_id in candidate_memories]
        stale_history_ids = [
            memory_id
            for memory_id in ranked_memory_ids
            if memory_id in self.stale_qa_writeback_memory_ids
        ]
        historical_operand_ids = [
            memory_id
            for memory_id in ranked_memory_ids
            if memory_id in self.historical_operand_memory_ids
            and memory_id not in self.stale_qa_writeback_memory_ids
        ]
        regular_memory_ids = [
            memory_id
            for memory_id in ranked_memory_ids
            if memory_id not in self.stale_qa_writeback_memory_ids
            and memory_id not in self.historical_operand_memory_ids
        ]

        selected_memory_ids: List[str] = []
        selected_memory_id_set = set()

        def add_memory_ids(memory_ids: Sequence[str], limit: Optional[int] = None) -> None:
            added = 0
            for memory_id in memory_ids:
                if memory_id in selected_memory_id_set:
                    continue
                if len(selected_memory_ids) >= memory_limit:
                    break
                selected_memory_ids.append(memory_id)
                selected_memory_id_set.add(memory_id)
                added += 1
                if limit is not None and added >= limit:
                    break

        round_id = int(self.meta.get("round") or 0)
        if round_id == 2 and (stale_history_ids or historical_operand_ids):
            reserved_history = min(2, len(historical_operand_ids)) + min(1, len(stale_history_ids))
            regular_limit = max(0, memory_limit - reserved_history)

            def record_value(memory_id: str, key: str, default: Any = None) -> Any:
                record = self.records_by_id.get(memory_id) or {}
                metadata = record.get("metadata") or {}
                value = record.get(key)
                return metadata.get(key, default) if value in (None, "") else value

            external_memory_ids = [
                memory_id
                for memory_id in regular_memory_ids
                if record_value(memory_id, "source_type", "external") == "external"
            ]
            latest_session_index = max(
                (int(record_value(memory_id, "session_index", 0) or 0) for memory_id in external_memory_ids),
                default=0,
            )
            latest_user_ids = [
                memory_id
                for memory_id in external_memory_ids
                if int(record_value(memory_id, "session_index", 0) or 0) == latest_session_index
                and record_value(memory_id, "speaker_slot") == "speaker_1"
            ]
            latest_user_ids.sort(
                key=lambda memory_id: (
                    bool(record_value(memory_id, "is_update_evidence", False)),
                    memory_scores[memory_id],
                    int(record_value(memory_id, "event_order", 0) or 0),
                ),
                reverse=True,
            )
            session_1_user_ids = [
                memory_id
                for memory_id in external_memory_ids
                if int(record_value(memory_id, "session_index", 0) or 0) == 1
                and record_value(memory_id, "speaker_slot") == "speaker_1"
            ]

            latest_budget = min(3, max(0, regular_limit - (1 if regular_limit > 1 else 0)))
            base_budget = min(3, max(0, regular_limit - latest_budget))
            add_memory_ids(latest_user_ids, latest_budget)
            add_memory_ids(session_1_user_ids, base_budget)
            add_memory_ids(historical_operand_ids, 2)
            add_memory_ids(stale_history_ids, 1)
            add_memory_ids(regular_memory_ids)
        else:
            add_memory_ids(ranked_memory_ids)

        memories = [candidate_memories[memory_id] for memory_id in selected_memory_ids]

        edge_candidates = []
        for edge in self.edges_by_sample.get(sample_key) or []:
            if edge.get("src_node_id") in selected_node_ids or edge.get("dst_node_id") in selected_node_ids:
                edge_candidates.append(edge)
        edge_candidates.sort(key=lambda edge: _safe_float(edge.get("confidence"), 0.0), reverse=True)
        component = self.components_by_sample.get(sample_key) or {}
        speaker_1_nodes = [node for node in selected_nodes if node.get("speaker_slot") == "speaker_1"]
        speaker_2_nodes = [node for node in selected_nodes if node.get("speaker_slot") == "speaker_2"]
        if not speaker_1_nodes:
            speaker_1_nodes = selected_nodes
        if not speaker_2_nodes:
            speaker_2_nodes = selected_nodes
        return {
            "memories": memories,
            "speaker_1_nodes": speaker_1_nodes,
            "speaker_2_nodes": speaker_2_nodes,
            "edges": edge_candidates[: max(1, int(top_k_edges))],
            "component": component,
            "snapshot_meta": self.meta,
        }
