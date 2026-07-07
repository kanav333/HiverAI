# Evaluation Summary

- Responses evaluated: **20**
- Mean overall score: **80.3 / 100** (median 80.0)
- Pass rate (overall >= 70): **15/20** (75%)
- Responses with a flagged possible hallucination: **2/20**

## Baseline metrics (for comparison only - see README for why these are insufficient alone)
- Mean ROUGE-L (vs. reference reply): 0.314
- Mean TF-IDF cosine similarity (vs. reference reply): 0.283

## Mean score per dimension (1-5 scale)
- resolution_correctness: 3.80
- groundedness: 4.40
- completeness: 4.25
- tone: 5.00
- actionability: 3.95

## Best-scoring examples
- `ex_0161` (positive_feedback): 100.0/100
- `ex_0146` (complaint_escalation): 100.0/100
- `ex_0057` (refund_request): 97.5/100

## Worst-scoring examples
- `ex_0132` (product_question): 57.5/100
  - low resolution_correctness (2): The candidate fails to provide the requested information immediately, instead promising to follow up later, whereas the reference provides the list directly.
  - low completeness (2): The candidate acknowledges the request but fails to actually provide the ingredient list requested by the customer.
- `ex_0041` (shipping_delay): 58.8/100
  - low resolution_correctness (2): The candidate fails to offer the replacement box and shipping refund provided in the reference, instead opting for a vague promise to investigate.
  - low actionability (2): The next steps are vague and passive, promising an investigation rather than providing the immediate resolution of a replacement or refund.
- `ex_0116` (account_access): 61.3/100
  - low resolution_correctness (2): The candidate fails to resolve the issue immediately as the reference did, instead opting to ask for more information and delay the resolution.
