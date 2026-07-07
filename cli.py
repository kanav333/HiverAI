"""Interactive single-email demo.

Usage:
    python cli.py --email path/to/email.json
    python cli.py --subject "..." --body "..."

email.json format: {"incoming_subject": "...", "incoming_body": "...", "customer_context": {...}}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.generator import generate_reply
from src.retrieval import TfidfRetriever
from src.schema import EmailExample


def load_train_corpus(data_path: Path) -> list[EmailExample]:
    examples = []
    with data_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(EmailExample.from_dict(json.loads(line)))
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", type=str, help="Path to a JSON file with incoming_subject/incoming_body")
    parser.add_argument("--subject", type=str, help="Inline subject (alternative to --email)")
    parser.add_argument("--body", type=str, help="Inline body (alternative to --email)")
    parser.add_argument("--data", type=str, default="data/emails.jsonl")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    if args.email:
        payload = json.loads(Path(args.email).read_text())
        subject = payload["incoming_subject"]
        body = payload["incoming_body"]
        context = payload.get("customer_context")
    elif args.subject and args.body:
        subject, body, context = args.subject, args.body, None
    else:
        raise SystemExit("Provide either --email <file.json> or both --subject and --body")

    corpus = load_train_corpus(Path(args.data))
    retriever = TfidfRetriever(corpus)

    print(f"Incoming subject: {subject}")
    print(f"Incoming body: {body}\n")
    print("Generating suggested reply...\n")

    result = generate_reply(subject, body, retriever, customer_context=context, k=args.k)

    print("=" * 60)
    print("SUGGESTED REPLY")
    print("=" * 60)
    print(result.generated_body)
    print("=" * 60)
    print(f"\nGrounded in past tickets: {result.retrieved_example_ids}")


if __name__ == "__main__":
    main()
