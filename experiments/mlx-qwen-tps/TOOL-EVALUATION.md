# Structured output and tool calling evaluation

This run measures whether Qwen3.5-2B 4-bit is useful as a fast local model for a narrow personal workflow: strict JSON responses, instruction following and read-only mocked tool decisions. It is a capability evaluation, not fine-tuning and not a general claim about tool use.

It keeps the throughput conclusions in [README.md](README.md) unchanged. The pinned model is `mlx-community/Qwen3.5-2B-MLX-4bit` at immutable revision `93760be4f1f69842a46bc13dbdc0f19e291392a3`.

## Fixed protocol

The checked-in bundle has 120 synthetic, non-sensitive cases:

- 40 structured-output cases
- 40 instruction-faithfulness cases
- 40 tool-calling cases: 24 required calls and 16 no-call decisions
- 30 cases in each 512, 1,024, 2,048 and 4,096-token bucket, with 10 cases from each track per bucket

The worker applies the pinned tokenizer's native Qwen chat template. It supplies tool schemas through that template and parses a call through the tokenizer's MLX-LM native parser. A call must also be exactly one `<tool_call>...</tool_call>` envelope: no Markdown fence, prefix, suffix or second envelope is accepted. The deterministic inert records in `tool_eval_fillers.json` pad the actual rendered initial prompt to the requested bucket through bucket plus 64 tokens; the worker rejects an initial prompt above 4,160 tokens. Each filler is an immutable object with exactly `archive`, `entry` and non-empty string `facts`; the worker validates that shape and inserts its canonical finite JSON form. It does not regenerate or paraphrase the checked-in filler artifact.

Tool schemas are fixed read-only synthetic declarations. A tool action is only a checked-in `mock_result` value held in memory. The evaluator does not provide callables and cannot use the network, shell, filesystem, clock, personal data or any mutable external state.

Each case runs greedy decoding, batch size one and at most 256 output tokens. The model loads once in one child process and receives one unscored warm-up. There is no prompt cache, batching, speculative decoding or model server.

## Raw and guarded scores

Every case first receives one raw response. Its raw result is retained even if it fails. If deterministic validation fails, the guard adds only a failure code or JSON Pointer and asks for one replacement response. It never includes a gold answer or repairs model text. A response that passes initial validation has no retry.

This is post-generation validation, not constrained decoding. It cannot make an invalid raw response valid retroactively; guarded score is reported separately from raw capability.

For a required call, only an exact validated expected call sees the case's in-memory mock result. The worker renders that result with the native tool-response template and generates one final answer. That final answer is separately scored for grounding. A final-answer failure does not receive another retry.

## Scores and measurements

All scoring is deterministic: complete JSON parsing, Draft 2020-12 validation, typed exact equality and explicit text constraints. There is no LLM judge or fuzzy match. The compact summary reports raw and guarded strict success with percentages and 95% Wilson intervals, plus per-track, bucket, constraint and tool-field metrics.

Each generation attempt records native-template/tokenisation time, prompt and generated token counts, TTFT, MLX prompt TPS, derived prompt-to-first-token time, MLX generation TPS, post-first-token decode time/TPS, inference and total time, finish reason, output characters and MLX active/cache/peak bytes. The parent also records free-memory floor, swap growth, sampled child RSS/VSZ/CPU, `vm_stat` changes, and initial/final battery and thermal output.

The parent stops and reaps the only model child if free memory falls below 10%, swap grows more than 1 GiB, monitoring fails, the child crashes or reaches 600 seconds. Essential `memory_pressure` and swap probes each have a one-second timeout; a timeout is a monitoring failure and stops the child. The worker sets a 10 GiB MLX memory guideline. Do not raise these limits to complete a run.

macOS does not safely expose calibrated energy, GPU utilisation, chassis temperature or per-process Metal allocation through this protocol. The evidence does not claim those metrics.

## Run once, after freezing inputs

Use the repository environment and ensure the Mac is on AC power. Do not run another model process or server. The runner is offline-only: it has no download flag and requires the pinned snapshot to already be in the repository cache.

```bash
.venv/bin/python experiments/mlx-qwen-tps/build_tool_eval_cases.py \
  --check experiments/mlx-qwen-tps/tool_eval_cases.jsonl
.venv/bin/python -m unittest discover -s experiments/mlx-qwen-tps/tests -v
.venv/bin/python -m compileall -q experiments/mlx-qwen-tps
.venv/bin/python experiments/mlx-qwen-tps/tool_eval.py preflight
.venv/bin/python experiments/mlx-qwen-tps/tool_eval.py run \
  --label qwen35-2b-q4 \
  --output experiments/mlx-qwen-tps/results/raw/tool-eval-qwen35-2b-q4.json
.venv/bin/python experiments/mlx-qwen-tps/analyze_tool_eval.py \
  --raw experiments/mlx-qwen-tps/results/raw/tool-eval-qwen35-2b-q4.json \
  --output experiments/mlx-qwen-tps/results/2026-08-13-m3-pro-tool-eval-summary.json
```

The raw path and summary path are create-only. The analyzer refuses a raw record if its model revision, case/filler hashes, schema or case IDs do not match. It verifies evaluator-source hashes against the repository blobs at the raw record's immutable `evaluator_commit`, rather than the current checkout: later evaluator hardening must not invalidate an already immutable run. The parent still validates a newly received child payload against its current checked-out files. The analyzer writes the raw file SHA-256 into the summary.

## Interpretation boundary

The predeclared gates are in the design document: raw structured schema validity 38/40, structured strict success 34/40, instruction strict success 34/40, must-call 22/24, must-not-call 15/16, exact arguments 20/24, end-to-end required-tool success 18/24, guarded overall strict success 90%, and zero real or mutable tool actions.

Passing only supports the tested schemas, tools and guard. A failed gate triggers failure analysis, not automatic LoRA training. Fine-tuning is worth considering only if at least five failures share a trainable pattern that validation and clearer prompt/schema/tool design do not resolve; any later training needs separate training and held-out bundles and must preserve latency and instruction faithfulness.
