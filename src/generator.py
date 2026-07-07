"""RAG + few-shot suggested-reply generator.

Given a new incoming email, retrieves the most similar past (email, reply) pairs
from the training split and uses them as few-shot grounding for Gemini to draft a
suggested reply. This is chosen over fine-tuning: no training infrastructure, every
generated reply is auditable back to the specific past tickets that grounded it, and
it's cheap/fast to iterate on (see README for the full trade-off discussion).
"""
from __future__ import annotations

from src.llm_client import generate_text
from src.retrieval import TfidfRetriever
from src.schema import EmailExample, GeneratedReply

SYSTEM_INSTRUCTION = """You are a customer support agent at Meadow Supply Co., a small \
e-commerce retailer that also sells a subscription box product. You are drafting a \
SUGGESTED reply for a human agent to review before sending - not sending it directly.

Ground rules:
- Only state facts that are present in the incoming email or the provided context \
(order numbers, amounts, dates, product names). NEVER invent specifics that aren't given.
- If information needed to resolve the ticket is missing (e.g. an order number the \
customer didn't include), ask for it rather than guessing or making one up.
- Match a warm, professional support tone - acknowledge the issue before jumping to \
the resolution.
- Be concrete about next steps and timelines where you can be.
- Do not add a signature/sign-off name - end after the substantive content.
- Keep it as short as the ticket allows - don't pad with unnecessary text."""


def build_prompt(incoming_subject: str, incoming_body: str,
                  few_shot: list[EmailExample], customer_context: dict | None) -> str:
    examples_text = "\n\n".join(
        f"--- Example past ticket ---\n"
        f"Subject: {ex.incoming_subject}\n"
        f"Customer email: {ex.incoming_body}\n"
        f"Agent's actual reply: {ex.reply_body}"
        for ex in few_shot
    )
    context_text = ""
    if customer_context:
        known = {k: v for k, v in customer_context.items() if v}
        if known:
            context_text = f"\n\nKnown account/order context for this customer: {known}"

    return (
        f"Here are similar past tickets and how they were actually resolved, for reference:\n\n"
        f"{examples_text}\n\n"
        f"---\n\n"
        f"Now draft a suggested reply to this NEW incoming ticket:\n\n"
        f"Subject: {incoming_subject}\n"
        f"Customer email: {incoming_body}"
        f"{context_text}\n\n"
        f"Write only the reply body, no subject line, no signature."
    )


def generate_reply(incoming_subject: str, incoming_body: str, retriever: TfidfRetriever,
                    customer_context: dict | None = None, k: int = 3,
                    example_id: str = "") -> GeneratedReply:
    query_text = f"{incoming_subject}\n\n{incoming_body}"
    few_shot = retriever.top_k(query_text, k=k)
    prompt = build_prompt(incoming_subject, incoming_body, few_shot, customer_context)
    reply_text = generate_text(prompt, system_instruction=SYSTEM_INSTRUCTION, temperature=0.7)
    return GeneratedReply(
        example_id=example_id,
        generated_body=reply_text,
        retrieved_example_ids=[ex.id for ex in few_shot],
    )
