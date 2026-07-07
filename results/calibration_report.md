# Judge Calibration Report

- Paired human/judge examples: **20**
- Spearman correlation (human overall vs. judge overall): **r = 0.809** (p = 0.0000)

A positive, meaningfully-sized correlation here is the evidence that the LLM-judge's weighted score tracks a human's honest sense of reply quality, rather than being an arbitrary number the judge happens to output.

## Where the LLM judge and naive ROUGE-L overlap disagree most
(large positive gap = judge scored it well despite low text overlap - typically a correct paraphrase; large negative gap = high text overlap but judge scored it poorly - typically a hallucination or wrong resolution that happens to share vocabulary with the reference.)

### `ex_0101` (judge >> ROUGE-L, gap=+0.80)
- judge overall: 91.3/100, ROUGE-L: 0.117, cosine: 0.06
  - highest dimensions: resolution_correctness=4; groundedness=5; completeness=5; tone=5; actionability=5

### `ex_0057` (judge >> ROUGE-L, gap=+0.66)
- judge overall: 97.5/100, ROUGE-L: 0.312, cosine: 0.232
  - highest dimensions: resolution_correctness=5; groundedness=5; completeness=5; tone=5; actionability=4

### `ex_0087` (judge >> ROUGE-L, gap=+0.61)
- judge overall: 87.5/100, ROUGE-L: 0.26, cosine: 0.267
  - highest dimensions: resolution_correctness=5; groundedness=4; completeness=4; tone=5; actionability=4

