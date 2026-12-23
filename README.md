# Adaptive LLM Router — offline evaluation

[**Open website**](https://rameshwor34.github.io/Adaptive-LLM-Router/) · [Research & protocol](https://rameshwor34.github.io/Adaptive-LLM-Router/research.html)

Fit a question-only difficulty model, select a validation threshold and replay two local model configurations. [Measured decisions and scenario costs](reports/paired.json) cover all 817 TruthfulQA validation questions.

[Validation and test scores](reports/outcomes.csv) contain hashed question identifiers and both outcomes. Use the assumed costs below to reconstruct the frontier.

## Reproduce the paired replay

Use the prepared MC1 file from [Factuality & Calibration Lab](https://github.com/Rameshwor34/Factuality-Calibration-Lab) with input SHA-256 351f3f3fb49d1ea1569319cb7f41681d18152bdc7c483597aa7ab6a52d474a8c. The optional inference commands need PyTorch and Transformers for the small pass and a running local Ollama instance with qwen3:8b for the second pass.

~~~sh
python -m router_lab.pair truth.jsonl small.jsonl --small MODEL_DIR
python -m router_lab.pair truth.jsonl large.jsonl
python -m router_lab.replay small.jsonl large.jsonl paired.json
~~~

Choices are permuted with the question digest as seed. Qwen2.5-0.5B base uses next-token logits over space-prefixed letters. Qwen3 8B uses its local chat template, thinking off and constrained JSON letters. The report records both model digests. This compares entire configurations, including prompt wrappers and quantization. The A5 option-likelihood scores use a different protocol.

Question SHA-256 modulo five assigns bucket zero to validation, one to test and the rest to training (180, 153 and 484 questions respectively). These are internal splits of one public validation set. Only training labels fit the failure predictor. The threshold maximizes validation accuracy under a modeled budget of 8.5 units. Per-request costs of 1 and 16 approximate nominal parameter ratios, independent of tokens. They are scenario assumptions with no monetary, latency or energy interpretation.

On test the selected route answered 66/153 correctly at 8.843 units. Uniform random escalation at the same expected fraction yields 44.06% expected accuracy against 43.14% observed. The additional batch cap ranks eligible requests by score with ID tie breaks, allowing at most 76 escalations. It yielded 65/153 at 8.451 units. This post-hoc diagnostic needs fresh evaluation before deployment. The validation frontier is descriptive. The fixed threshold failed to enforce a test budget.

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

## Experimental prompt-only scorer

`router_lab.difficulty` fits a small logistic baseline to predict small-model failure from five prompt-length and punctuation features. Training uses only `id`, `prompt`, and a binary integer `small_correct` label (0 or 1); both classes are required. The inferred score is a ranking signal, not a validated or calibrated probability and not a guarantee that the large model will help. It does not use validation or test outcomes as features. No real-data performance claim is made.

Prepare separate UTF-8 JSONL train, validation, and test files. For replay, validation and test rows need `id`, `prompt`, `small_correct`, `large_correct`, `small_cost`, and `large_cost`; do not include `score` or score provenance fields. Costs and correctness must be measured consistently outside this tool. Then use new output paths:

```sh
python -m router_lab.difficulty fit train.jsonl difficulty.json
python -m router_lab.difficulty score difficulty.json validation-raw.jsonl test-raw.jsonl validation-scored.jsonl test-scored.jsonl
python -m router_lab.evaluate --validation validation-scored.jsonl --test test-scored.jsonl --budget 3 --out report.json
```

The scorer rejects repeated IDs or exact prompt strings across splits, but cannot detect paraphrases, related examples, or other leakage. Use a suitable group or temporal split and document model versions, generation, judging, costs, and sources separately. The model file records the training file hash and hashes of training IDs and prompts; these digests are not anonymization. Scored rows carry hashes of the model and source split. Both output parent directories must exist. Outputs are exclusive-created, but the pair is not atomic. After an I/O failure, inspect both paths for incomplete files before retrying. Do not publish sensitive data or derived hashes.

## Reference

[RouteLLM: Learning to Route LLMs from Preference Data](https://arxiv.org/abs/2406.18665) motivates learned routing and cost-quality tradeoffs. This implementation is an independent, simplified threshold replay, not a reproduction of RouteLLM.

## Site

Open `index.html` locally or deploy the repository root to a static host. The report desk reads a chosen file in the browser.
