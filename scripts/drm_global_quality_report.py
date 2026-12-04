#!/usr/bin/env python3
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def _norm(text: str) -> str:
    return " ".join(str(text or "").split()).lower()


def _opening(text: str, n: int = 4) -> str:
    toks = re.findall(r"[a-z0-9']+", _norm(text))
    return " ".join(toks[:n]) if toks else ""


def _analyze_file(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} is not list dataset")
    qs = []
    artifacts = 0
    missing_old_new = 0
    qa_total = 0
    for conv in data:
        qa_list = conv.get("qa") or []
        for qa in qa_list:
            qa_total += 1
            q = str(qa.get("question", ""))
            if q:
                qs.append(_norm(q))
            if "answer_old" not in qa or "answer_new" not in qa:
                missing_old_new += 1
            if "??" in q or "?. " in q or ".." in q:
                artifacts += 1
    uniq = len(set(qs))
    q_dup = 1 - (uniq / len(qs) if qs else 1)
    oc = Counter(_opening(q) for q in qs if q)
    top_share = (oc.most_common(1)[0][1] / len(qs)) if qs and oc else 0.0
    return {
        "samples": len(data),
        "qa_total": qa_total,
        "missing_old_new": missing_old_new,
        "question_dup_ratio": round(q_dup, 4),
        "opening_top_share": round(top_share, 4),
        "question_artifacts": artifacts,
    }


def main():
    parser = argparse.ArgumentParser(description="Global quality report for DRM se/ep/tool datasets.")
    parser.add_argument("--se", required=True)
    parser.add_argument("--ep", required=True)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    out = {
        "se": _analyze_file(Path(args.se)),
        "ep": _analyze_file(Path(args.ep)),
        "tool": _analyze_file(Path(args.tool)),
    }
    out["overall"] = {
        "all_missing_old_new": out["se"]["missing_old_new"] + out["ep"]["missing_old_new"] + out["tool"]["missing_old_new"],
        "max_opening_top_share": max(
            out["se"]["opening_top_share"], out["ep"]["opening_top_share"], out["tool"]["opening_top_share"]
        ),
        "avg_question_dup_ratio": round(
            (out["se"]["question_dup_ratio"] + out["ep"]["question_dup_ratio"] + out["tool"]["question_dup_ratio"]) / 3.0,
            4,
        ),
    }

    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {output}")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
