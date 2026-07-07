# AI Email Suggested-Response System

Given an incoming customer-support email, this system generates a suggested reply by
learning from a dataset of past emails and the replies that were actually sent — and,
most importantly, **measures how good each generated reply is and why**.

It runs end-to-end on a **free** Google Gemini API key (no billing/credit card required).

---

## What this does, in one picture

```
                                                  ┌───────────────────────────────┐
 incoming email ──► TF-IDF retrieval over ──► RAG + few-shot ──► suggested reply   │
                    120 past tickets           prompt (Gemini)         │           │
                                                                       ▼           │
 reference reply (what a human actually sent) ───────────►  EVALUATOR              │
                                                            • 5-dimension LLM judge │
                                                            • regex hallucination   │
                                                              check                 │
                                                            • ROUGE-L + cosine      │
                                                              baselines             │
                                                                       │           │
                                                                       ▼           │
                                        per-response scores  +  overall system score│
                                                                                    │
      validated by: human-vs-judge Spearman correlation (calibrate_judge.py) ◄──────┘
```

The evaluation is the core of the project — see [§3](#3-measuring-accuracy-the-core).

---

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Get a FREE Gemini API key (no card needed): https://aistudio.google.com/apikey
cp .env.example .env
# then paste your key into .env:  GEMINI_API_KEY=...

# 3. (optional) regenerate the dataset — a prebuilt data/emails.jsonl is already committed
python data/generate_dataset.py

# 4. Run the full pipeline: generate + evaluate the held-out test emails
python scripts/run_pipeline.py
#   -> results/eval_report.json   (per-response scores)
#   -> results/eval_summary.md    (overall system score)

# 5. Validate that the judge tracks real quality (after hand-scoring a subset — see §3)
python scripts/calibrate_judge.py

# 6. Try a single email interactively
python cli.py --email data/sample_email.json
```

> **Free-tier note.** Gemini's free tier caps requests per minute *and* per day — and
> the daily cap is **per model**. `src/llm_client.py` handles this automatically: it
> retries with backoff on per-minute limits and **rotates across a pool of Gemini
> models** (`gemini-flash-latest`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`, ...)
> when a model's daily quota is exhausted, so a full run completes on one free key.
> Both the dataset generator and the eval pipeline are also **resumable** — progress is
> saved incrementally, so if quota runs out entirely, just re-run later and it picks up
> where it left off. Set `GEMINI_MODEL` in `.env` to prefer a specific model first.

---

## 1. The dataset

**Where it came from.** The dataset is **synthetic**, built in two stages that are both
committed and reproducible:

1. **12 hand-authored seed examples** (`data/seed_examples.json`) — written by hand (not
   by a model), one or more per category, in three distinct agent voices (empathetic,
   formal, terse-professional). These anchor the tone, structure, and realism.
2. **LLM expansion** (`data/generate_dataset.py`) — Gemini is given the seeds as few-shot
   context and asked to produce many *new, varied* tickets per category (different
   customer names, sentiment, issue specifics, personas). Output is committed to
   `data/emails.jsonl`.

Each record is a realistic `(incoming email, reply the agent sent)` pair with metadata:
`id`, `category`, `incoming_subject`, `incoming_body`, `customer_context` (order id /
product / prior thread where relevant), `reply_body`, `agent_persona`, `tags`, `source`.

**The 10 categories** model a real shared support inbox: `order_status`, `shipping_delay`,
`refund_request`, `billing_issue`, `cancellation`, `technical_support`, `account_access`,
`product_question`, `complaint_escalation`, `positive_feedback`.

**Why this is representative.** Real support inboxes are (a) bounded to a handful of
recurring intents, (b) mostly single-resolution per ticket (a refund is approved or it
isn't; a bug has a known workaround or it doesn't), and (c) written in varying human tone.
The dataset reproduces all three. Anchoring on hand-written seeds keeps the tone honest;
LLM expansion gives volume and variety without hand-writing 150 emails.

**Honest limitations.** It is synthetic, so there is no real PII and no genuine
distribution of weird real-world edge cases; tickets are single-turn (one email → one
reply), not long back-and-forth threads; and because seeds and expansions share a model
family, style diversity is narrower than a real multi-agent inbox. These are called out
so the accuracy numbers below are read in the right context.

---

## 2. The response generator (Gen AI)

`src/generator.py` + `src/retrieval.py`.

For a new incoming email:

1. **Retrieve** the 3 most similar past tickets from the *training* split using TF-IDF +
   cosine similarity (`src/retrieval.py`) — fully local, no embedding API or extra key.
2. **Ground the generation** by putting those 3 `(email, actual reply)` pairs into the
   prompt as few-shot examples, alongside a support-agent system persona and the new
   email, and calling Gemini (`gemini-2.5-flash-lite` by default).
3. The system prompt explicitly instructs the model to **only state facts present in the
   input and to ask for missing information rather than invent it** — this is exactly what
   the groundedness metric later checks.

**Why RAG + few-shot, not fine-tuning?**

| | RAG + few-shot (chosen) | Fine-tuning |
|---|---|---|
| Infrastructure | None — off-the-shelf model | Training pipeline, hosting |
| Auditability | High — you can see the exact past tickets that grounded each reply (`retrieved_example_ids`) | Low — style is baked into opaque weights |
| Iteration cost | Free / instant | Retrain per change |
| Style consistency | Slightly lower, mitigated by persona prompt + retrieval | Higher |

For a bounded-category support inbox where **traceability of each suggestion matters**
(an agent should be able to see "this reply was based on these past resolutions"), RAG +
few-shot is the stronger fit. The one trade-off — less baked-in stylistic consistency — is
mitigated by the persona system prompt and by grounding on real past replies.

---

## 3. Measuring accuracy (the core)

`src/evaluator.py`. **This is the part the project is really about.**

### What "accurate" means for a suggested reply

Exact string match is the wrong bar: two replies can use completely different words and
both be correct, and a reply can copy the reference's vocabulary while inventing a wrong
order number. So "accurate" is defined as a **weighted combination of five independent
dimensions**, each scored 1–5 by an LLM judge against the reference reply and the incoming
email:

| Dimension | Weight | Question |
|---|---:|---|
| **resolution_correctness** | 0.35 | Does it reach the *same substantive resolution/action* as the reference (same refund/replace/deny decision, same troubleshooting)? |
| **groundedness** | 0.25 | Does it avoid inventing facts (order #s, amounts, policies) not in the input? |
| **completeness** | 0.15 | Does it address *every* issue raised, not just the first? |
| **tone** | 0.15 | Appropriately empathetic/professional for support? |
| **actionability** | 0.10 | Clear, concrete next steps? |

Overall score = weighted sum, rescaled from the 1–5 range to **0–100**. Correctness and
groundedness carry 60% of the weight because a suggested support reply that reaches the
wrong resolution or hallucinates an order number is *harmful*, not just stylistically off —
that's the failure mode that actually matters in a helpdesk.

### Why an LLM judge — and why not *only* an LLM judge

- **Judge (`resolution_correctness`, `completeness`, `tone`, `actionability`)** — these are
  semantic judgments that overlap metrics genuinely can't make. The judge returns a score
  **and a one-sentence rationale per dimension** (via Gemini's native structured-output
  mode), so every number is explainable, not a black box.
- **Deterministic groundedness check** — I don't trust an LLM's numeracy for hallucination
  detection, so a **regex heuristic** (`check_groundedness`) extracts every number, order
  ID, and dollar amount from the generated reply and flags any that don't appear in the
  incoming email or known context. Those flags are (a) reported directly per-response and
  (b) fed to the judge as evidence for the groundedness dimension. This is a concrete,
  reproducible check, not a vibe.
- **Baseline overlap metrics (ROUGE-L, TF-IDF cosine)** — computed and reported for every
  response, but **explicitly labeled as insufficient alone.** They exist to *demonstrate*
  why naive overlap fails (see below), not to score the system.

### Validating that the metric reflects real quality

A metric is only trustworthy if it tracks what a human would actually judge. `scripts/calibrate_judge.py`
does exactly this:

1. You hand-score a subset of generated replies 1–5 for overall quality **without looking
   at the judge's scores** (stored in `results/human_calibration_scores.json`).
2. The script computes the **Spearman rank correlation** between your scores and the
   judge's weighted overall score.
3. It also surfaces the responses where the **judge and ROUGE-L disagree most** — the
   concrete evidence that overlap metrics are the wrong tool:
   - *large positive gap* (judge high, ROUGE-L low) → a **correct paraphrase** that naive
     overlap wrongly penalizes.
   - *large negative gap* (ROUGE-L high, judge low) → a reply that **reuses the
     reference's words but reaches a wrong/hallucinated resolution** — exactly what overlap
     rewards and the judge/groundedness-check catch.

A meaningfully positive correlation is the evidence that the overall score is a stand-in
for human judgment rather than an arbitrary number.

### Actual results (committed in `results/`)

From the run on the 20-example held-out test split (`results/eval_summary.md`):

| Metric | Value |
|---|---|
| **Overall system score** | **80.3 / 100** mean (median 80.0) |
| Pass rate (≥ 70/100) | 15/20 (75%) |
| Hallucination flags | 2/20 responses |
| Mean dimension scores (1–5) | correctness 3.80 · groundedness 4.40 · completeness 4.25 · tone 5.00 · actionability 3.95 |
| Baselines (for contrast) | ROUGE-L 0.314 · TF-IDF cosine 0.283 |

**Metric validation** (`results/calibration_report.md`): across all 20 test responses,
blind human scores vs. the judge's overall score give **Spearman r = 0.809 (p < 0.0001)** —
strong evidence the metric tracks real quality.

The baseline-failure evidence is concrete: e.g. `ex_0101` scores **ROUGE-L 0.117**
(near-zero overlap) but **91/100 from the judge** — it resolves the ticket correctly with
entirely different wording, which overlap metrics wrongly punish. Conversely the two
hallucination-flagged replies show high fluency but invented order numbers the regex
check caught. The worst performers (e.g. `ex_0132` at 57.5) fail for the *right* reason:
the judge's rationale states it "fails to actually provide the ingredient list requested" —
a real resolution failure, not a style quibble.

### Reporting: per-response and overall

`scripts/run_pipeline.py` writes:

- **`results/eval_report.json`** — per response: the generated reply, all 5 dimension
  scores + rationales, the groundedness flags, ROUGE-L and cosine baselines, and the
  overall 0–100 score.
- **`results/eval_summary.md`** — the **overall system score** (mean/median overall, pass
  rate at a ≥70/100 bar), mean per dimension, baseline-metric means for comparison, and
  the best/worst examples with the reasons they scored low.

---

## How AI tools were used

- **Building the system:** this repository was built with the help of **Claude Code**
  (Anthropic's CLI agent) — scaffolding, the retrieval/generation/evaluation modules, the
  scripts, and this README were written collaboratively with it.
- **In the system itself:** **Google Gemini** (free tier) is the generative model for both
  (a) expanding the dataset from hand-written seeds and (b) drafting suggested replies, and
  it is also the **LLM judge** in the evaluator. The judge uses a *different prompt and a
  temperature of 0*, and is given the human reference reply plus the deterministic
  groundedness flags as grounding, to keep grading as objective as a model-based grader can
  be.

---

## Repository layout

```
data/
  seed_examples.json      hand-authored anchor examples (source of truth for tone)
  generate_dataset.py     resumable Gemini expansion -> emails.jsonl
  emails.jsonl            committed dataset (so the repo runs without regenerating)
src/
  schema.py               dataclasses for examples / replies / eval results
  retrieval.py            TF-IDF retriever (local, no API)
  generator.py            RAG + few-shot reply generator
  evaluator.py            5-dim LLM judge + regex hallucination check + baselines
  llm_client.py           thin Gemini wrapper (retry/backoff, structured output)
scripts/
  run_pipeline.py         end-to-end: generate + evaluate + report
  calibrate_judge.py      human-vs-judge correlation + baseline-disagreement examples
cli.py                    single-email interactive demo
results/                  generated reports
```
