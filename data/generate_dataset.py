"""Expand the 12 hand-authored seed examples into a ~150-example synthetic dataset
of (incoming email, actual reply sent) pairs, using Gemini's free tier.

Usage:
    python data/generate_dataset.py [--per-category 15] [--out data/emails.jsonl]

Each seed example anchors tone/format for its category. For every category we ask
Gemini to generate several *new*, *varied* tickets (different customer names, issue
specifics, sentiment, and agent persona) in one batch call, then parse and validate
the structured JSON response. Categories with more than one seed use all of their
seeds as few-shot context.

Writes incrementally after each category (so a rate-limit failure partway through
doesn't lose earlier work) and is resumable: re-running with the same --out skips
categories that already have enough synthetic examples.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_client import generate_json  # noqa: E402

CATEGORIES = [
    "order_status",
    "shipping_delay",
    "refund_request",
    "billing_issue",
    "cancellation",
    "technical_support",
    "account_access",
    "product_question",
    "complaint_escalation",
    "positive_feedback",
]

PERSONAS = ["empathetic", "formal", "terse_professional"]

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "examples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "incoming_subject": {"type": "string"},
                    "incoming_body": {"type": "string"},
                    "reply_body": {"type": "string"},
                    "agent_persona": {
                        "type": "string",
                        "enum": PERSONAS,
                    },
                    "customer_context": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string", "nullable": True},
                            "product": {"type": "string", "nullable": True},
                            "prior_thread": {"type": "string", "nullable": True},
                        },
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["incoming_subject", "incoming_body", "reply_body", "agent_persona", "tags"],
            },
        }
    },
    "required": ["examples"],
}

SYSTEM_INSTRUCTION = """You are helping build a synthetic training dataset of realistic customer-support \
email tickets and the replies a real support agent sent back, for a small e-commerce \
retailer called "Meadow Supply Co." that also sells a subscription box product.

Write like a real, slightly imperfect human agent, not a corporate FAQ page:
- Vary sentence length and structure across examples. Don't reuse the same opening line.
- Vary customer names, tone (calm, frustrated, curt, apologetic, grateful), and specificity.
- Replies must ONLY state facts consistent with the incoming email or customer_context \
provided in the ticket you are writing - do not invent policy details that contradict \
common sense (e.g. don't promise something absurd), but you may invent plausible order \
numbers, dollar amounts, and dates as long as they're internally consistent within that \
single example.
- Every example must be a genuinely different scenario within its category - no near-duplicates.
- Keep emails realistically short (a real customer email, not an essay)."""


def build_prompt(category: str, seeds: list[dict], n: int) -> str:
    seed_text = "\n\n".join(
        f"--- Seed example ({s['agent_persona']} persona) ---\n"
        f"Subject: {s['incoming_subject']}\n"
        f"Customer email: {s['incoming_body']}\n"
        f"Agent reply: {s['reply_body']}"
        for s in seeds
    )
    return (
        f"Category: {category}\n\n"
        f"Here are {len(seeds)} real seed example(s) for this category to match the style of:\n\n"
        f"{seed_text}\n\n"
        f"Now generate {n} NEW, distinct examples in this same category. Rotate agent_persona "
        f"across {PERSONAS} roughly evenly. Return only the JSON object matching the schema."
    )


def load_existing(out_path: Path) -> tuple[list[dict], int]:
    if not out_path.exists():
        return [], 1
    records = []
    with out_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    max_id = max((int(r["id"].split("_")[1]) for r in records), default=0)
    return records, max_id + 1


def append_records(out_path: Path, records: list[dict]) -> None:
    with out_path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=15)
    parser.add_argument("--out", type=str, default="data/emails.jsonl")
    parser.add_argument("--batch-size", type=int, default=5, help="examples requested per API call")
    parser.add_argument("--max-batch-retries", type=int, default=3)
    args = parser.parse_args()

    seeds_path = Path(__file__).resolve().parent / "seed_examples.json"
    seeds = json.loads(seeds_path.read_text())
    seeds_by_category: dict[str, list[dict]] = {}
    for s in seeds:
        seeds_by_category.setdefault(s["category"], []).append(s)

    missing = set(CATEGORIES) - set(seeds_by_category)
    if missing:
        raise SystemExit(f"No seed examples for categories: {missing}")

    out_path = Path(__file__).resolve().parent.parent / args.out
    existing_records, next_id = load_existing(out_path)

    if not existing_records:
        # Seed the file with the hand-authored examples first.
        seed_records = []
        for s in seeds:
            record = dict(s)
            record["id"] = f"ex_{next_id:04d}"
            record["source"] = "hand_authored_seed"
            seed_records.append(record)
            next_id += 1
        append_records(out_path, seed_records)
        existing_records = seed_records
        print(f"Wrote {len(seed_records)} hand-authored seed examples to {out_path}")

    synthetic_count_by_cat: dict[str, int] = {}
    for r in existing_records:
        if r.get("source") == "gemini_synthetic":
            synthetic_count_by_cat[r["category"]] = synthetic_count_by_cat.get(r["category"], 0) + 1

    for category in CATEGORIES:
        already = synthetic_count_by_cat.get(category, 0)
        remaining = args.per_category - already
        if remaining <= 0:
            print(f"[{category}] already has {already} synthetic examples, skipping.")
            continue
        seeds_for_cat = seeds_by_category[category]
        print(f"[{category}] generating {remaining} more synthetic examples...")

        while remaining > 0:
            n = min(args.batch_size, remaining)
            prompt = build_prompt(category, seeds_for_cat, n)
            batch_ok = False
            for attempt in range(args.max_batch_retries):
                try:
                    result = generate_json(
                        prompt, response_schema=RESPONSE_SCHEMA, system_instruction=SYSTEM_INSTRUCTION,
                        max_output_tokens=8192,
                    )
                    batch_ok = True
                    break
                except Exception as e:  # noqa: BLE001 - truncated/malformed JSON or transient error
                    print(f"  batch attempt {attempt + 1}/{args.max_batch_retries} failed ({e}); retrying...")
            if not batch_ok:
                print(f"  giving up on this batch for {category} after {args.max_batch_retries} attempts; "
                      f"moving on with what we have (re-run this script later to top up).")
                break

            examples = result.get("examples", [])
            new_records = []
            for ex in examples:
                record = {
                    "id": f"ex_{next_id:04d}",
                    "category": category,
                    "incoming_subject": ex["incoming_subject"],
                    "incoming_body": ex["incoming_body"],
                    "reply_body": ex["reply_body"],
                    "agent_persona": ex.get("agent_persona", "formal"),
                    "tags": ex.get("tags", []),
                    "customer_context": ex.get("customer_context"),
                    "source": "gemini_synthetic",
                }
                new_records.append(record)
                next_id += 1
            append_records(out_path, new_records)
            remaining -= len(new_records) if new_records else n  # avoid infinite loop on empty response
            done = args.per_category - remaining
            print(f"  ...+{len(new_records)} examples ({done}/{args.per_category}), saved to disk")

    all_records, _ = load_existing(out_path)
    print(f"\nTotal examples in {out_path}: {len(all_records)}")
    by_cat: dict[str, int] = {}
    for r in all_records:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    for cat, count in sorted(by_cat.items()):
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
