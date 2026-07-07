"""Validate that the LLM-judge's overall score tracks real quality, rather than being
an arbitrary number.

Reads results/eval_report.json (from run_pipeline.py) plus a small hand-labeled file
(results/human_calibration_scores.json) where each entry is a 1-5 "how good is this
reply, honestly" score assigned by reading the generated reply WITHOUT looking at the
judge's scores first. Computes the Spearman rank correlation between the human scores
and the judge's weighted overall score, and surfaces concrete examples where the weak
baseline metrics (ROUGE-L / TF-IDF cosine) disagree with the judge - the core evidence
for "why the judge metric is the right one, not just a plausible-sounding one."

Usage:
    python scripts/calibrate_judge.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.stats import spearmanr  # noqa: E402


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    report_path = root / "results" / "eval_report.json"
    human_path = root / "results" / "human_calibration_scores.json"

    if not report_path.exists():
        raise SystemExit("results/eval_report.json not found - run scripts/run_pipeline.py first.")
    if not human_path.exists():
        raise SystemExit(
            "results/human_calibration_scores.json not found.\n"
            "Create it as a JSON object mapping example_id -> {\"human_score\": 1-5, \"notes\": \"...\"}\n"
            "by reading a subset of generated replies in results/eval_report.json and scoring them\n"
            "yourself BEFORE looking at the judge's scores for those same examples."
        )

    report = {r["example_id"]: r for r in json.loads(report_path.read_text())}
    human_scores = json.loads(human_path.read_text())

    missing = [eid for eid in human_scores if eid not in report]
    if missing:
        print(f"Warning: {len(missing)} human-scored ids not found in eval_report.json: {missing}")

    paired = [
        (human_scores[eid]["human_score"], report[eid]["overall_score"])
        for eid in human_scores if eid in report
    ]
    if len(paired) < 5:
        raise SystemExit(f"Only {len(paired)} paired scores found - need at least 5 for a meaningful correlation.")

    human_vals, judge_vals = zip(*paired)
    corr, p_value = spearmanr(human_vals, judge_vals)

    print(f"Paired examples: {len(paired)}")
    print(f"Spearman correlation (human 1-5 vs. judge overall 0-100): r = {corr:.3f}  (p = {p_value:.4f})")

    # Baseline-metric disagreement examples: cases where ROUGE-L is low but judge score
    # is high (paraphrase penalized by naive overlap) or ROUGE-L is high but judge is low
    # (surface similarity but wrong/hallucinated content).
    disagreements = []
    for eid in human_scores:
        if eid not in report:
            continue
        r = report[eid]
        judge_norm = r["overall_score"] / 100
        rouge = r["rouge_l"]
        gap = judge_norm - rouge
        disagreements.append((abs(gap), gap, eid, r))
    disagreements.sort(reverse=True)

    lines = [
        "# Judge Calibration Report",
        "",
        f"- Paired human/judge examples: **{len(paired)}**",
        f"- Spearman correlation (human overall vs. judge overall): **r = {corr:.3f}** (p = {p_value:.4f})",
        "",
        "A positive, meaningfully-sized correlation here is the evidence that the LLM-judge's "
        "weighted score tracks a human's honest sense of reply quality, rather than being an "
        "arbitrary number the judge happens to output.",
        "",
        "## Where the LLM judge and naive ROUGE-L overlap disagree most",
        "(large positive gap = judge scored it well despite low text overlap - typically a correct "
        "paraphrase; large negative gap = high text overlap but judge scored it poorly - typically "
        "a hallucination or wrong resolution that happens to share vocabulary with the reference.)",
        "",
    ]
    for _, gap, eid, r in disagreements[:3]:
        direction = "judge >> ROUGE-L" if gap > 0 else "ROUGE-L >> judge"
        lines.append(f"### `{eid}` ({direction}, gap={gap:+.2f})")
        lines.append(f"- judge overall: {r['overall_score']}/100, ROUGE-L: {r['rouge_l']}, "
                      f"cosine: {r['tfidf_cosine']}")
        low_dims = [ds for ds in r["dimension_scores"] if ds["score"] <= 2]
        high_dims = [ds for ds in r["dimension_scores"] if ds["score"] >= 4]
        if low_dims:
            lines.append(f"  - lowest dimensions: " + "; ".join(f"{d['name']}={d['score']} ({d['rationale']})" for d in low_dims))
        if high_dims:
            lines.append(f"  - highest dimensions: " + "; ".join(f"{d['name']}={d['score']}" for d in high_dims))
        lines.append("")

    out_path = root / "results" / "calibration_report.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
