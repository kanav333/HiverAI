"""End-to-end pipeline: load dataset -> split train/test -> build retriever ->
generate a suggested reply for each held-out test email -> evaluate it -> write
per-response and aggregate reports to results/.

Usage:
    python scripts/run_pipeline.py [--data data/emails.jsonl] [--test-size 30]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator import DIMENSION_ORDER, evaluate_reply  # noqa: E402
from src.generator import generate_reply  # noqa: E402
from src.retrieval import TfidfRetriever  # noqa: E402
from src.schema import EmailExample  # noqa: E402


def load_examples(path: Path) -> list[EmailExample]:
    examples = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(EmailExample.from_dict(json.loads(line)))
    return examples


def split_train_test(examples: list[EmailExample], test_size: int) -> tuple[list[EmailExample], list[EmailExample]]:
    # Deterministic split: last `test_size` examples (by id) held out, stratified
    # roughly evenly across categories by taking every Nth example per category.
    by_category: dict[str, list[EmailExample]] = {}
    for ex in examples:
        by_category.setdefault(ex.category, []).append(ex)

    test: list[EmailExample] = []
    train: list[EmailExample] = []
    n_categories = len(by_category)
    per_category_test = max(1, test_size // n_categories)

    for cat_examples in by_category.values():
        cat_examples = sorted(cat_examples, key=lambda e: e.id)
        cut = min(per_category_test, len(cat_examples) - 1) if len(cat_examples) > 1 else 0
        test.extend(cat_examples[-cut:] if cut else [])
        train.extend(cat_examples[: len(cat_examples) - cut] if cut else cat_examples)

    return train, test[:test_size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/emails.jsonl")
    parser.add_argument("--test-size", type=int, default=30)
    parser.add_argument("--k", type=int, default=3, help="few-shot examples retrieved per generation")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    examples = load_examples(root / args.data)
    print(f"Loaded {len(examples)} examples")

    train, test = split_train_test(examples, args.test_size)
    print(f"Train (retrieval corpus): {len(train)}   Test (held out): {len(test)}")

    retriever = TfidfRetriever(train)

    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    report_path = results_dir / "eval_report.json"

    # Resumable: reload any prior partial results and skip already-evaluated examples,
    # so free-tier quota interruptions never lose progress.
    results: list[dict] = []
    if report_path.exists():
        try:
            results = json.loads(report_path.read_text())
        except json.JSONDecodeError:
            results = []
    done_ids = {r["example_id"] for r in results}
    if done_ids:
        print(f"Resuming: {len(done_ids)} examples already evaluated, skipping those.")

    for i, ex in enumerate(test, 1):
        if ex.id in done_ids:
            continue
        print(f"[{i}/{len(test)}] generating + evaluating {ex.id} ({ex.category})...")
        generated = generate_reply(
            ex.incoming_subject, ex.incoming_body, retriever,
            customer_context=ex.customer_context, k=args.k, example_id=ex.id,
        )
        eval_result = evaluate_reply(
            example_id=ex.id,
            incoming_subject=ex.incoming_subject,
            incoming_body=ex.incoming_body,
            reference_body=ex.reply_body,
            generated_body=generated.generated_body,
            customer_context=ex.customer_context,
        )
        record = eval_result.to_dict()
        record["category"] = ex.category
        record["incoming_subject"] = ex.incoming_subject
        record["retrieved_example_ids"] = generated.retrieved_example_ids
        results.append(record)
        print(f"    overall={record['overall_score']}  rougeL={record['rouge_l']}  cosine={record['tfidf_cosine']}"
              f"  flags={len(record['groundedness_flags'])}")

        # Save after every example so an interruption costs nothing.
        with report_path.open("w") as f:
            json.dump(results, f, indent=2)

    write_summary(results, results_dir / "eval_summary.md")
    print(f"\nWrote {len(results)} evaluated responses to results/eval_report.json")
    print("Wrote results/eval_summary.md")


def write_summary(results: list[dict], out_path: Path) -> None:
    overall_scores = [r["overall_score"] for r in results]
    rouge_scores = [r["rouge_l"] for r in results]
    cosine_scores = [r["tfidf_cosine"] for r in results]

    dim_means = {}
    for dim in DIMENSION_ORDER:
        vals = [ds["score"] for r in results for ds in r["dimension_scores"] if ds["name"] == dim]
        dim_means[dim] = statistics.mean(vals) if vals else 0.0

    pass_threshold = 70.0
    n_pass = sum(1 for s in overall_scores if s >= pass_threshold)
    n_flagged = sum(1 for r in results if r["groundedness_flags"])

    ranked = sorted(results, key=lambda r: r["overall_score"])
    worst = ranked[:3]
    best = ranked[-3:][::-1]

    lines = [
        "# Evaluation Summary",
        "",
        f"- Responses evaluated: **{len(results)}**",
        f"- Mean overall score: **{statistics.mean(overall_scores):.1f} / 100**"
        f" (median {statistics.median(overall_scores):.1f})",
        f"- Pass rate (overall >= {pass_threshold:.0f}): **{n_pass}/{len(results)}**"
        f" ({100 * n_pass / len(results):.0f}%)",
        f"- Responses with a flagged possible hallucination: **{n_flagged}/{len(results)}**",
        "",
        "## Baseline metrics (for comparison only - see README for why these are insufficient alone)",
        f"- Mean ROUGE-L (vs. reference reply): {statistics.mean(rouge_scores):.3f}",
        f"- Mean TF-IDF cosine similarity (vs. reference reply): {statistics.mean(cosine_scores):.3f}",
        "",
        "## Mean score per dimension (1-5 scale)",
    ]
    for dim, mean in dim_means.items():
        lines.append(f"- {dim}: {mean:.2f}")

    lines.append("")
    lines.append("## Best-scoring examples")
    for r in best:
        lines.append(f"- `{r['example_id']}` ({r['category']}): {r['overall_score']}/100")

    lines.append("")
    lines.append("## Worst-scoring examples")
    for r in worst:
        lines.append(f"- `{r['example_id']}` ({r['category']}): {r['overall_score']}/100")
        for ds in r["dimension_scores"]:
            if ds["score"] <= 2:
                lines.append(f"  - low {ds['name']} ({ds['score']}): {ds['rationale']}")

    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
