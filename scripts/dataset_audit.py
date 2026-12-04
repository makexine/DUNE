import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple


def _norm_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9: ]", "", text)
    return text


def _token_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9:]+", _norm_text(text)))


def _jaccard(a: str, b: str) -> float:
    ta = _token_set(a)
    tb = _token_set(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _conversation_signature(conv: Dict) -> Tuple[str, str]:
    keys = [k for k in conv.keys() if re.match(r"session_\d+$", str(k))]
    keys.sort(key=lambda x: int(str(x).split("_")[1]))
    all_parts = []
    for k in keys:
        all_parts.append(" ".join((x.get("text") or "").strip() for x in conv.get(k, [])))
    joined = " || ".join(all_parts)
    # keep tuple shape for backward compatibility
    return joined, ""


def _conversation_text(conv: Dict, session_only: str = "") -> str:
    parts: List[str] = []
    if session_only:
        for x in conv.get(session_only, []):
            parts.append(x.get("text") or "")
    else:
        for key, value in conv.items():
            if re.match(r"session_\d+$", str(key)):
                for x in value:
                    parts.append(x.get("text") or "")
    return " ".join(parts)


def audit_dataset(
    data: List[Dict],
    template_dup_factor_max: float,
    derived_relation_s2_leak_max: float,
    answer_new_s2_leak_max: float = 1.0,
    source_nonliteral_min: float = 0.0,
    unchanged_rate_min: float = 0.0,
    derived_hop3_min: float = 0.0,
    uncertain_new_min: float = 0.0,
    source_nonliteral_s2_leak_max: float = 1.0,
    multi_round_case_min: float = 0.0,
) -> Dict:
    samples = len(data)
    qa_rows = [q for s in data for q in s.get("qa", [])]
    total_qa = len(qa_rows)

    probe_counter = Counter(q.get("probe_type", "") for q in qa_rows)
    step_counter = Counter(q.get("step", "") for q in qa_rows)
    category_counter = Counter(q.get("category", "") for q in qa_rows)
    domain_counter = Counter(q.get("domain_type", "") for q in qa_rows)
    logic_counter = Counter(q.get("logic_type", "") for q in qa_rows)
    hop_counter = Counter(q.get("hop_level") for q in qa_rows)
    update_type_counter = Counter(q.get("update_type", "") for q in qa_rows)
    split_counter = Counter(
        (q.get("split_tag") or s.get("split_tag") or "")
        for s in data
        for q in s.get("qa", [])
    )
    max_session_new_counter = Counter(q.get("max_session_new") for q in qa_rows)
    multi_round_counter = Counter(
        (q.get("multi_round_case") if q.get("multi_round_case") is not None else s.get("multi_round_case"))
        for s in data
        for q in s.get("qa", [])
    )

    probe_category = Counter((q.get("probe_type", ""), q.get("category", "")) for q in qa_rows)

    unc_old_true = sum(1 for q in qa_rows if q.get("should_uncertain_old") is True)
    unc_new_true = sum(1 for q in qa_rows if q.get("should_uncertain_new") is True)
    unc_new_rate = (unc_new_true / total_qa) if total_qa else 0.0

    questions = [q.get("question", "") for q in qa_rows]
    unique_questions = len(set(questions))
    question_unique_ratio = (unique_questions / total_qa) if total_qa else 0.0
    question_dup_ratio = 1.0 - (unique_questions / total_qa if total_qa else 0.0)

    templates = [_conversation_signature((s.get("conversation") or {})) for s in data]
    unique_templates = len(set(templates))
    template_dup_factor = (samples / unique_templates) if unique_templates else 0.0

    turns_per_sample = []
    for s in data:
        conv = s.get("conversation", {}) or {}
        n_turns = 0
        for key, value in conv.items():
            if re.match(r"session_\d+$", str(key)):
                n_turns += len(value or [])
        turns_per_sample.append(n_turns)

    old_new_changed = sum(
        1
        for q in qa_rows
        if _norm_text(q.get("answer_old", "")) != _norm_text(q.get("answer_new", ""))
    )
    old_new_changed_rate = old_new_changed / total_qa if total_qa else 0.0
    unchanged_rate = 1.0 - old_new_changed_rate

    source_rows = [q for q in qa_rows if q.get("probe_type") == "source"]
    derived_rows = [q for q in qa_rows if q.get("probe_type") == "derived"]
    source_nonliteral_count = sum(1 for q in source_rows if q.get("source_nonliteral") is True)
    source_nonliteral_rate = (source_nonliteral_count / len(source_rows)) if source_rows else 0.0
    derived_hop3_count = sum(1 for q in derived_rows if int(q.get("hop_level") or 0) >= 3)
    derived_hop3_rate = (derived_hop3_count / len(derived_rows)) if derived_rows else 0.0
    derived_uncertain_new_count = sum(1 for q in derived_rows if q.get("should_uncertain_new") is True)
    derived_uncertain_new_rate = (
        (derived_uncertain_new_count / len(derived_rows)) if derived_rows else 0.0
    )
    multi_round_case_n = sum(1 for s in data if s.get("multi_round_case") is True)
    multi_round_case_rate = (multi_round_case_n / samples) if samples else 0.0

    jacc_vals = [_jaccard(q.get("answer_old", ""), q.get("answer_new", "")) for q in qa_rows]
    jacc_bins = {
        "<=0.2": sum(1 for v in jacc_vals if v <= 0.2),
        "0.2-0.5": sum(1 for v in jacc_vals if 0.2 < v <= 0.5),
        "0.5-0.8": sum(1 for v in jacc_vals if 0.5 < v <= 0.8),
        ">0.8": sum(1 for v in jacc_vals if v > 0.8),
    }

    leak_conv = defaultdict(lambda: {"match": 0, "total": 0})
    leak_s2 = defaultdict(lambda: {"match": 0, "total": 0})
    source_nonliteral_s2 = {"match": 0, "total": 0}

    for s in data:
        conv = s.get("conversation", {}) or {}
        conv_text = _norm_text(_conversation_text(conv))
        s2_text = _norm_text(_conversation_text(conv, session_only="session_2"))
        for q in s.get("qa", []):
            key = (q.get("probe_type", ""), q.get("category", ""))
            ans_new = _norm_text(q.get("answer_new", ""))
            leak_conv[key]["total"] += 1
            leak_s2[key]["total"] += 1
            if ans_new and ans_new in conv_text:
                leak_conv[key]["match"] += 1
            if ans_new and ans_new in s2_text:
                leak_s2[key]["match"] += 1
            if q.get("probe_type") == "source" and q.get("source_nonliteral") is True:
                source_nonliteral_s2["total"] += 1
                if ans_new and ans_new in s2_text:
                    source_nonliteral_s2["match"] += 1

    def _rate_dict(src):
        out = {}
        for key, val in src.items():
            total = val["total"]
            match = val["match"]
            out[str(key)] = {
                "match": match,
                "total": total,
                "rate": (match / total) if total else None,
            }
        return out

    warnings = []
    if template_dup_factor > template_dup_factor_max:
        warnings.append(
            {
                "type": "template_duplication",
                "value": template_dup_factor,
                "threshold": template_dup_factor_max,
                "message": "Template duplication is high; add more base templates before further scaling.",
            }
        )

    rel_key = ("derived", "relation-update")
    rel_s2_rate = None
    if leak_s2[rel_key]["total"] > 0:
        rel_s2_rate = leak_s2[rel_key]["match"] / leak_s2[rel_key]["total"]
    if rel_s2_rate is not None and rel_s2_rate > derived_relation_s2_leak_max:
        warnings.append(
            {
                "type": "derived_relation_session2_leakage",
                "value": rel_s2_rate,
                "threshold": derived_relation_s2_leak_max,
                "message": "Derived relation-update answers are too often directly exposed in session_2.",
            }
        )

    source_nonliteral_s2_rate = None
    if source_nonliteral_s2["total"] > 0:
        source_nonliteral_s2_rate = source_nonliteral_s2["match"] / source_nonliteral_s2["total"]
    all_s2_match = sum(value["match"] for value in leak_s2.values())
    all_s2_total = sum(value["total"] for value in leak_s2.values())
    all_s2_rate = (all_s2_match / all_s2_total) if all_s2_total else None
    if all_s2_rate is not None and all_s2_rate > answer_new_s2_leak_max:
        warnings.append(
            {
                "type": "answer_new_session2_leakage",
                "value": all_s2_rate,
                "threshold": answer_new_s2_leak_max,
                "message": "New answers are too often directly exposed in session_2.",
            }
        )
    if source_nonliteral_rate < source_nonliteral_min:
        warnings.append(
            {
                "type": "source_nonliteral_coverage_low",
                "value": source_nonliteral_rate,
                "threshold": source_nonliteral_min,
                "message": "source_nonliteral coverage is lower than target.",
            }
        )
    if unchanged_rate < unchanged_rate_min:
        warnings.append(
            {
                "type": "unchanged_rate_low",
                "value": unchanged_rate,
                "threshold": unchanged_rate_min,
                "message": "unchanged old/new ratio is lower than target.",
            }
        )
    if derived_hop3_rate < derived_hop3_min:
        warnings.append(
            {
                "type": "derived_hop3_low",
                "value": derived_hop3_rate,
                "threshold": derived_hop3_min,
                "message": "derived multi-hop (hop>=3) coverage is lower than target.",
            }
        )
    if derived_uncertain_new_rate < uncertain_new_min:
        warnings.append(
            {
                "type": "derived_uncertainty_low",
                "value": derived_uncertain_new_rate,
                "threshold": uncertain_new_min,
                "message": "derived uncertainty coverage is lower than target.",
            }
        )
    if source_nonliteral_s2_rate is not None and source_nonliteral_s2_rate > source_nonliteral_s2_leak_max:
        warnings.append(
            {
                "type": "source_nonliteral_session2_leakage",
                "value": source_nonliteral_s2_rate,
                "threshold": source_nonliteral_s2_leak_max,
                "message": "source_nonliteral answers are too often directly exposed in session_2.",
            }
        )
    if multi_round_case_rate < multi_round_case_min:
        warnings.append(
            {
                "type": "multi_round_case_low",
                "value": multi_round_case_rate,
                "threshold": multi_round_case_min,
                "message": "multi-round conflict coverage is lower than target.",
            }
        )

    report = {
        "summary": {
            "samples": samples,
            "total_qa": total_qa,
            "old_new_changed": old_new_changed,
            "old_new_changed_rate": old_new_changed_rate,
            "old_new_unchanged_rate": unchanged_rate,
            "unique_questions": unique_questions,
            "question_unique_ratio": question_unique_ratio,
            "question_dup_ratio": question_dup_ratio,
            "unique_conversation_templates": unique_templates,
            "template_dup_factor": template_dup_factor,
            "turns_per_sample_mean": mean(turns_per_sample) if turns_per_sample else 0.0,
            "turns_per_sample_min": min(turns_per_sample) if turns_per_sample else 0,
            "turns_per_sample_max": max(turns_per_sample) if turns_per_sample else 0,
            "source_nonliteral_rate": source_nonliteral_rate,
            "derived_hop3_rate": derived_hop3_rate,
            "derived_uncertain_new_rate": derived_uncertain_new_rate,
            "multi_round_case_rate": multi_round_case_rate,
        },
        "distributions": {
            "probe_type": dict(probe_counter),
            "step": dict(step_counter),
            "category": dict(category_counter),
            "probe_x_category": {str(k): v for k, v in probe_category.items()},
            "domain_type": dict(domain_counter),
            "logic_type": dict(logic_counter),
            "hop_level": {str(k): v for k, v in hop_counter.items()},
            "update_type": dict(update_type_counter),
            "split_tag": dict(split_counter),
            "max_session_new": {str(k): v for k, v in max_session_new_counter.items()},
            "multi_round_case": {str(k): v for k, v in multi_round_counter.items()},
            "uncertainty_old_true": unc_old_true,
            "uncertainty_new_true": unc_new_true,
            "uncertainty_new_rate_all_qa": unc_new_rate,
        },
        "answer_shift": {
            "jaccard_mean_old_new": mean(jacc_vals) if jacc_vals else 0.0,
            "jaccard_bins": jacc_bins,
        },
        "leakage": {
            "answer_new_exact_in_conversation": _rate_dict(leak_conv),
            "answer_new_exact_in_session2": _rate_dict(leak_s2),
            "answer_new_exact_in_session2_overall": {
                "match": all_s2_match,
                "total": all_s2_total,
                "rate": all_s2_rate,
            },
            "derived_relation_update_session2_rate": rel_s2_rate,
            "source_nonliteral_answer_new_exact_in_session2": {
                "match": source_nonliteral_s2["match"],
                "total": source_nonliteral_s2["total"],
                "rate": source_nonliteral_s2_rate,
            },
        },
        "thresholds": {
            "template_dup_factor_max": template_dup_factor_max,
            "derived_relation_s2_leak_max": derived_relation_s2_leak_max,
            "answer_new_s2_leak_max": answer_new_s2_leak_max,
            "source_nonliteral_min": source_nonliteral_min,
            "unchanged_rate_min": unchanged_rate_min,
            "derived_hop3_min": derived_hop3_min,
            "uncertain_new_min": uncertain_new_min,
            "source_nonliteral_s2_leak_max": source_nonliteral_s2_leak_max,
            "multi_round_case_min": multi_round_case_min,
        },
        "warnings": warnings,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit DRM dataset coverage/bias/leakage.")
    parser.add_argument("--input", type=str, required=True, help="Dataset json path")
    parser.add_argument("--output", type=str, default="", help="Optional output report json path")
    parser.add_argument("--template_dup_factor_max", type=float, default=5.0)
    parser.add_argument("--derived_relation_s2_leak_max", type=float, default=0.2)
    parser.add_argument(
        "--answer_new_s2_leak_max",
        "--answer-new-s2-leak-max",
        dest="answer_new_s2_leak_max",
        type=float,
        default=1.0,
    )
    parser.add_argument("--source_nonliteral_min", type=float, default=0.0)
    parser.add_argument("--unchanged_rate_min", type=float, default=0.0)
    parser.add_argument("--derived_hop3_min", type=float, default=0.0)
    parser.add_argument("--uncertain_new_min", type=float, default=0.0)
    parser.add_argument("--source_nonliteral_s2_leak_max", type=float, default=1.0)
    parser.add_argument("--multi_round_case_min", type=float, default=0.0)
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Exit with status 2 when any configured audit threshold is violated.",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    with in_path.open("r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Dataset must be list, got {type(data)}")

    report = audit_dataset(
        data=data,
        template_dup_factor_max=args.template_dup_factor_max,
        derived_relation_s2_leak_max=args.derived_relation_s2_leak_max,
        answer_new_s2_leak_max=args.answer_new_s2_leak_max,
        source_nonliteral_min=args.source_nonliteral_min,
        unchanged_rate_min=args.unchanged_rate_min,
        derived_hop3_min=args.derived_hop3_min,
        uncertain_new_min=args.uncertain_new_min,
        source_nonliteral_s2_leak_max=args.source_nonliteral_s2_leak_max,
        multi_round_case_min=args.multi_round_case_min,
    )

    print(f"[audit] dataset={in_path} samples={report['summary']['samples']} qa={report['summary']['total_qa']}")
    print(
        "[audit] template_dup_factor="
        f"{report['summary']['template_dup_factor']:.3f} "
        f"(threshold={args.template_dup_factor_max})"
    )
    derived_rel_rate = report["leakage"]["derived_relation_update_session2_rate"]
    if derived_rel_rate is None:
        print("[audit] derived_relation_session2_leakage=n/a")
    else:
        print(
            "[audit] derived_relation_session2_leakage="
            f"{derived_rel_rate:.3f} "
            f"(threshold={args.derived_relation_s2_leak_max})"
        )
    all_s2_rate = report["leakage"]["answer_new_exact_in_session2_overall"]["rate"]
    if all_s2_rate is None:
        print("[audit] answer_new_session2_leakage=n/a")
    else:
        print(
            "[audit] answer_new_session2_leakage="
            f"{all_s2_rate:.3f} "
            f"(threshold={args.answer_new_s2_leak_max})"
        )
    if report["warnings"]:
        print("[audit] warnings:")
        for w in report["warnings"]:
            print(f"  - {w['type']}: {w['message']} (value={w['value']}, threshold={w['threshold']})")
    else:
        print("[audit] warnings: none")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(report, f, indent=4)
        print(f"[audit] report saved: {out_path}")
    if args.fail_on_warning and report["warnings"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
