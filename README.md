# Adaptive LLM Router — offline evaluation

[**Open website**](https://rameshwor34.github.io/Adaptive-LLM-Router/) · [Research & protocol](https://rameshwor34.github.io/Adaptive-LLM-Router/research.html)

A reproducible paired replay of difficulty-based routing between two models. A score available **before** generation decides which model receives each request. This repository evaluates an externally supplied score and paired outcomes; it does not yet train a router, serve models, or call APIs. No empirical model results are claimed. The example files are four-row synthetic fixtures, not a benchmark.

## Run

Python 3.10+; no third-party runtime dependencies.

```sh
python -m unittest discover -s tests -v
python -m router_lab.evaluate --validation examples/validation.jsonl --test examples/test.jsonl --budget 3 --out report.json
```

UTF-8 JSONL rows require unique string `id`, `score` in [0,1] (higher means more likely to need the large model), `small_correct` and `large_correct` (binary judged outcomes on the same request), and nonnegative finite `small_cost` and `large_cost` in the same declared units per request. Both route costs should include scoring overhead, input and output tokens, retries and any other charged work. A cascade that calls both models must record both costs in its large-route field. This tool models direct routing, not latency or concurrent serving.

On validation, it evaluates every distinct score threshold, including all-small and all-large, with `score >= threshold` selecting the large model. Ties stay together. Under the supplied mean-cost budget it chooses maximum accuracy; ties prefer lower cost, then higher threshold. It freezes that threshold for the disjoint test split, checks ID overlap, compares all-small and all-large, and records exact input hashes. The reported validation frontier removes cost/accuracy-dominated points. It is a validation frontier—not an unbiased estimate of the test frontier. Budget feasibility on validation is not a guarantee on a shifted test distribution.

## Study design

Create paired model outputs on the same prompts, same decoding conditions and independently judged rubric. Train a difficulty or preference scorer on a separate training set; compute scores without test labels or future outcomes. Separate train, validation and test by prompt family or source to reduce leakage. Compare fixed-model, random and intent-based baselines on matched budgets; report per-task and subgroup accuracy, cost, latency, uncertainty, failure modes and confidence intervals. A good router should justify the cost of its own scoring and external judgment. Repeat across seeds and dataset shifts; do not select thresholds on the test set. Validate a deployment with traffic controls, monitoring and fallback before real use.

This is an offline replay with binary quality, not an online service or proof of production readiness. Costs and labels must be measured externally. Synthetic numbers demonstrate mechanics only. Do not publish sensitive requests or outputs.

## Reference

[RouteLLM: Learning to Route LLMs from Preference Data](https://arxiv.org/abs/2406.18665) motivates learned routing and cost-quality tradeoffs. This implementation is an independent, simplified threshold replay, not a reproduction of RouteLLM.

## Site

Open `index.html` locally or deploy the repository root to a static host. The report desk reads a chosen file in the browser.
