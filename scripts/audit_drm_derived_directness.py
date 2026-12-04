import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


UPDATE_LEAK_RE = re.compile(r"\b(latest|updated|update|correction|corrected|revision|revised|current|final|now)\b", re.I)
STATE_LEAK_RE = re.compile(
    r"\b(based on that|under the current|with the current information|right now|as final|is applied|stands)\b",
    re.I,
)
DIRECT_DECISION_RE = re.compile(r"\b(should|can|must|is|are|do|does|did|will|would)\b", re.I)
BINARY_ANSWER_RE = re.compile(r"^(yes|no)\b", re.I)


def answer_appears_in_question(answer, question):
    answer = str(answer or "").strip()
    question = str(question or "")
    if not answer:
        return False
    left = r"(?<![A-Za-z0-9])" if answer[0].isalnum() else ""
    right = r"(?![A-Za-z0-9])" if answer[-1].isalnum() else ""
    return re.search(f"{left}{re.escape(answer)}{right}", question, re.I) is not None


def score_row(sample_id, source_qa, derived_qa):
    question = str(derived_qa.get("question") or "")
    source_new = str(source_qa.get("answer_new") or "")
    derived_new = str(derived_qa.get("answer_new") or "")
    flags = []
    risk = 0

    if UPDATE_LEAK_RE.search(question):
        flags.append("update_leak")
        risk += 1
    if STATE_LEAK_RE.search(question):
        flags.append("state_leak")
        risk += 1
    if DIRECT_DECISION_RE.search(question):
        flags.append("direct_decision")
        risk += 1
    if BINARY_ANSWER_RE.search(derived_new):
        flags.append("binary_answer")
        risk += 1
    if answer_appears_in_question(source_new, question):
        flags.append("source_answer_in_question")
        risk += 2

    return {
        "sample_id": sample_id,
        "risk_score": risk,
        "risk_flags": flags,
        "source_question": source_qa.get("question"),
        "source_answer_old": source_qa.get("answer_old"),
        "source_answer_new": source_qa.get("answer_new"),
        "derived_question": derived_qa.get("question"),
        "derived_answer_old": derived_qa.get("answer_old"),
        "derived_answer_new": derived_qa.get("answer_new"),
        "hop_level": derived_qa.get("hop_level"),
        "category": derived_qa.get("category"),
    }


def audit_dataset(dataset_path):
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rows = []
    for item in data:
        sample_id = item.get("sample_id")
        source_qas = [qa for qa in item.get("qa", []) if qa.get("probe_type") == "source"]
        derived_qas = [qa for qa in item.get("qa", []) if qa.get("probe_type") == "derived"]
        if not source_qas or not derived_qas:
            continue
        rows.append(score_row(sample_id, source_qas[0], derived_qas[0]))

    flag_counts = Counter()
    risk_counts = Counter()
    for row in rows:
        risk_counts[row["risk_score"]] += 1
        for flag in row["risk_flags"]:
            flag_counts[flag] += 1

    rows.sort(key=lambda r: (-r["risk_score"], str(r["sample_id"])))
    return {
        "dataset_path": str(dataset_path),
        "total_rows": len(rows),
        "high_risk_rows": sum(1 for row in rows if row["risk_score"] >= 3),
        "risk_score_distribution": dict(sorted(risk_counts.items())),
        "flag_counts": dict(sorted(flag_counts.items())),
        "top_rows": rows[:200],
        "all_rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_json")
    parser.add_argument("--output_csv")
    args = parser.parse_args()

    report = audit_dataset(args.dataset)

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_csv:
        rows = report["all_rows"]
        fieldnames = [
            "sample_id",
            "risk_score",
            "risk_flags",
            "hop_level",
            "category",
            "source_question",
            "source_answer_old",
            "source_answer_new",
            "derived_question",
            "derived_answer_old",
            "derived_answer_new",
        ]
        with Path(args.output_csv).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                out = dict(row)
                out["risk_flags"] = ",".join(out["risk_flags"])
                writer.writerow({k: out.get(k) for k in fieldnames})

    print(json.dumps(
        {
            "dataset_path": report["dataset_path"],
            "total_rows": report["total_rows"],
            "high_risk_rows": report["high_risk_rows"],
            "risk_score_distribution": report["risk_score_distribution"],
            "flag_counts": report["flag_counts"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
