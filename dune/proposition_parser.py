from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Tuple

import spacy
from spacy.tokens import Doc, Span, Token


SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj", "expl"}
OBJ_DEPS = {"dobj", "obj", "attr", "acomp", "oprd", "iobj", "pobj"}
VERB_DEPS = {"ROOT", "conj", "ccomp", "xcomp", "advcl", "relcl"}
TIME_ENTITY_TYPES = {"DATE", "TIME"}
TIME_WORD_RE = re.compile(
    r"\b(today|yesterday|tomorrow|tonight|this|next|last|ago|later|earlier|morning|afternoon|evening|midnight)\b",
    re.IGNORECASE,
)


def _stable_id(parts: Iterable[str]) -> str:
    src = "||".join(str(x) for x in parts)
    return hashlib.md5(src.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=2)
def _get_nlp(model_name: str = "en_core_web_sm"):
    """
    Load spaCy English dependency parser once.
    """
    return spacy.load(model_name)


def _span_text_from_subtree(token: Token) -> str:
    toks = list(token.subtree)
    toks.sort(key=lambda t: t.i)
    return " ".join(t.text for t in toks).strip()


def _find_subject(verb: Token) -> Optional[Token]:
    for ch in verb.children:
        if ch.dep_ in SUBJ_DEPS:
            return ch
    if verb.dep_ == "conj" and verb.head is not None:
        for ch in verb.head.children:
            if ch.dep_ in SUBJ_DEPS:
                return ch
    return None


def _find_objects(verb: Token) -> List[Tuple[str, Token]]:
    out: List[Tuple[str, Token]] = []
    for ch in verb.children:
        if ch.dep_ in OBJ_DEPS:
            out.append((ch.dep_, ch))
        elif ch.dep_ == "prep":
            for pobj in ch.children:
                if pobj.dep_ == "pobj":
                    out.append((f"prep:{ch.text}", pobj))
    return out


def _predicate_text(verb: Token) -> str:
    parts = []
    aux = [c for c in verb.children if c.dep_ in {"aux", "auxpass"}]
    aux = sorted(aux, key=lambda t: t.i)
    parts.extend([a.text for a in aux])
    parts.append(verb.lemma_.lower() if verb.lemma_ else verb.text.lower())
    prt = [c for c in verb.children if c.dep_ == "prt"]
    prt = sorted(prt, key=lambda t: t.i)
    if prt:
        parts.extend([p.text.lower() for p in prt])
    return " ".join(parts).strip()


def _modality(verb: Token) -> Optional[str]:
    for ch in verb.children:
        if ch.dep_ == "aux" and ch.tag_ == "MD":
            return ch.text.lower()
    return None


def _is_negated(verb: Token) -> bool:
    return any(ch.dep_ == "neg" for ch in verb.children)


def _time_refs(sent: Span) -> List[str]:
    refs = []
    for ent in sent.ents:
        if ent.label_ in TIME_ENTITY_TYPES:
            refs.append(ent.text)
    if TIME_WORD_RE.search(sent.text):
        refs.append("relative_time_marker")
    seen = set()
    uniq = []
    for r in refs:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def _verb_candidates(sent: Span) -> List[Token]:
    out = []
    for tok in sent:
        if tok.pos_ in {"VERB", "AUX"} and tok.dep_ in VERB_DEPS:
            out.append(tok)
    return out


def _confidence(subject: str, obj: str, negated: bool, modality: Optional[str]) -> float:
    score = 0.45
    if subject:
        score += 0.2
    if obj:
        score += 0.2
    if negated:
        score += 0.05
    if modality:
        score += 0.05
    return round(min(score, 0.95), 2)


def extract_propositions_from_text(
    text: str,
    *,
    memory_id: str,
    metadata: Optional[Dict[str, Any]] = None,
    model_name: str = "en_core_web_sm",
) -> List[Dict[str, Any]]:
    """
    Parse one memory text into proposition-level nodes.
    """
    text = (text or "").strip()
    if not text:
        return []
    metadata = metadata or {}

    doc: Doc = _get_nlp(model_name)(text)
    nodes: List[Dict[str, Any]] = []
    for sent_idx, sent in enumerate(doc.sents):
        sent_text = sent.text.strip()
        if not sent_text:
            continue
        trefs = _time_refs(sent)
        verbs = _verb_candidates(sent)
        for v_idx, verb in enumerate(verbs):
            subj_tok = _find_subject(verb)
            subj = _span_text_from_subtree(subj_tok) if subj_tok is not None else ""
            objs = _find_objects(verb)

            if not objs:
                obj_items = [("none", "")]
            else:
                obj_items = [(rel, _span_text_from_subtree(tok)) for rel, tok in objs]

            pred = _predicate_text(verb)
            negated = _is_negated(verb)
            modal = _modality(verb)

            for rel, obj in obj_items:
                node_id = "prop_" + _stable_id([memory_id, sent_idx, v_idx, subj, pred, obj, rel])
                nodes.append(
                    {
                        "node_id": node_id,
                        "node_type": "proposition",
                        "memory_id": memory_id,
                        "sentence_index": sent_idx,
                        "sentence_text": sent_text,
                        "subject": subj,
                        "predicate": pred,
                        "object": obj,
                        "object_relation": rel,
                        "negated": negated,
                        "modality": modal,
                        "time_refs": trefs,
                        "state": "active",
                        "confidence": _confidence(subj, obj, negated, modal),
                        "source_type": metadata.get("source_type"),
                        "timestamp": metadata.get("timestamp"),
                        "speaker": metadata.get("speaker"),
                        "session_id": metadata.get("session_id"),
                        "session_index": metadata.get("session_index"),
                        "extractor": "spacy_dep_v1",
                    }
                )
    return nodes


def extract_from_memory_records(
    records: List[Dict[str, Any]],
    *,
    model_name: str = "en_core_web_sm",
) -> List[Dict[str, Any]]:
    """
    records: [
      {"memory_id": "...", "memory": "...", "metadata": {...}},
      ...
    ]
    """
    out: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        memory_text = (rec.get("memory") or rec.get("text") or "").strip()
        if not memory_text:
            continue
        memory_id = rec.get("memory_id") or rec.get("id") or f"m_{idx}"
        metadata = rec.get("metadata") or {}
        out.extend(
            extract_propositions_from_text(
                memory_text,
                memory_id=str(memory_id),
                metadata=metadata,
                model_name=model_name,
            )
        )
    return out
