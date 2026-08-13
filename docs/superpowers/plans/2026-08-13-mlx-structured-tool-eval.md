# MLX structured output and tool calling evaluation implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a safe, deterministic 120-case evaluation of Qwen3.5-2B 4-bit structured output, instruction faithfulness and mocked tool calling, then publish the evidence and findings in a PR stacked on PR #1.

**Architecture:** Keep the existing benchmark and four-prompt quality check intact. Add a pure scoring library, a deterministic checked-in case builder, one serial MLX worker, a guarded parent runner and a summary builder. Reuse PR #1's immutable model resolver, exclusive lock, preflight and fail-closed supervisor; extend supervision only with optional read-only host telemetry.

**Tech Stack:** Python 3.12, `mlx==0.32.0`, `mlx-lm==0.31.3`, `jsonschema==4.25.1`, standard-library `unittest`, JSONL, macOS read-only telemetry commands.

---

## File map

- `experiments/mlx-qwen-tps/build_tool_eval_cases.py`: build and check the frozen 120-case bundle.
- `experiments/mlx-qwen-tps/tool_eval_cases.jsonl`: checked-in logical cases and gold checks.
- `experiments/mlx-qwen-tps/tool_eval_fillers.json`: inert padding records used to reach prompt-token buckets.
- `experiments/mlx-qwen-tps/tool_eval_lib.py`: case validation, deterministic scoring, retry feedback, aggregation and hashes.
- `experiments/mlx-qwen-tps/tool_eval_worker.py`: one model load, native Qwen rendering/parsing, raw attempt, optional retry, mock result and per-attempt MLX telemetry.
- `experiments/mlx-qwen-tps/tool_eval.py`: safe parent CLI, child supervision and immutable raw result creation.
- `experiments/mlx-qwen-tps/analyze_tool_eval.py`: derive the compact summary from raw evidence.
- `experiments/mlx-qwen-tps/benchlib.py`: add pure parsers for process and macOS virtual-memory telemetry.
- `experiments/mlx-qwen-tps/bench.py`: add optional host/process telemetry to the existing supervisor without changing default benchmark behaviour.
- `experiments/mlx-qwen-tps/tests/test_tool_eval_lib.py`: pure case, scorer, retry and aggregation tests.
- `experiments/mlx-qwen-tps/tests/test_benchlib.py`: telemetry parser and supervisor regression tests.
- `experiments/mlx-qwen-tps/requirements.txt`: add the direct JSON Schema dependency.
- `experiments/mlx-qwen-tps/requirements-lock.txt`: exact resolved dependencies.
- `experiments/mlx-qwen-tps/TOOL-EVALUATION.md`: reproducible protocol and commands.
- `experiments/mlx-qwen-tps/TOOL-EVALUATION-RESULTS.md`: detailed evidence-led report.
- `experiments/mlx-qwen-tps/results/raw/tool-eval-qwen35-2b-q4.json`: full measured evidence.
- `experiments/mlx-qwen-tps/results/2026-08-13-m3-pro-tool-eval-summary.json`: hash-bound aggregate result.

### Task 1: Add the deterministic case and scorer contract

**Files:**
- Create: `experiments/mlx-qwen-tps/tests/test_tool_eval_lib.py`
- Create: `experiments/mlx-qwen-tps/tool_eval_lib.py`

- [ ] **Step 1: Write failing case-bundle tests**

Add tests that call `validate_case_bundle()` with valid structured, instruction and tool cases. Add separate failures for duplicate IDs, an unknown track, a target outside `{512, 1024, 2048, 4096}`, a mutable tool, a missing schema and more than one allowed retry.

Use the public contract:

```python
validate_case_bundle(cases, expected_count=120)
```

- [ ] **Step 2: Run the case tests and confirm the missing-module failure**

Run:

```bash
.venv/bin/python -m unittest experiments/mlx-qwen-tps/tests/test_tool_eval_lib.py -v
```

Expected: import failure for `tool_eval_lib`.

- [ ] **Step 3: Implement case validation**

Create constants for the 3 tracks and 4 token buckets. Require 120 unique IDs, 40 cases per track, 30 per bucket and 10 track cases per bucket. Require JSON-compatible values, one user message, `max_tokens` from 1 to 256, and `max_retries == 1`.

For tool cases, require 2 or 3 tools with `type == "function"`, unique allowlisted names, JSON Schema parameters and `read_only == true`. Reject schema descriptions containing network, shell, write, delete or mutation capabilities.

- [ ] **Step 4: Run the focused tests and confirm they pass**

Run the command from Step 2. Expected: the case-validation tests pass.

- [ ] **Step 5: Write failing structured-output scorer tests**

Cover:

```python
score_structured(case, '{"status":"ready","count":3}')
```

Assert separate `parse_pass`, `schema_pass`, `semantic_pass`, `strict_pass` and failure codes. Test valid output, fenced JSON, trailing prose, missing required field, wrong type, extra field and schema-valid but wrong value.

- [ ] **Step 6: Implement strict JSON and schema scoring**

Use `json.loads()` on the complete stripped output and `Draft202012Validator`. Do not strip fences or search for a JSON substring. Compare the parsed object with the typed expected value for semantic equality.

- [ ] **Step 7: Write failing instruction scorer tests**

Test `exact_text`, `lines_equal`, `line_count`, `word_count`, `required_substrings`, `forbidden_substrings`, `ordered_substrings` and `regex_fullmatch`. Assert atomic passed/total counts and strict pass only when all checks pass.

- [ ] **Step 8: Implement deterministic instruction scoring**

Return one result per named check. Do not use fuzzy matching, embeddings or an LLM judge.

- [ ] **Step 9: Write failing tool scorer tests**

Cover correct call, wrong tool, missing call, false call, unknown tool, missing argument, wrong type, extra argument, exact argument pass, per-field accuracy, no-call response constraints and grounded final-answer constraints.

Use parsed calls shaped as:

```python
{"name": "get_weather", "arguments": {"location": "Pune", "date": "2026-08-14"}}
```

- [ ] **Step 10: Implement tool and final-answer scoring**

Validate calls against the offered allowlist and Draft 2020-12 parameter schema. Compare expected name and arguments using typed equality. Score no-call text and final answer with the instruction scorer.

- [ ] **Step 11: Write failing retry-feedback and aggregate tests**

Require feedback to include failure codes or JSON Pointers without any expected value. Test Wilson intervals, percentages, guard uplift, category counts and distribution statistics with known samples.

- [ ] **Step 12: Implement retry and aggregate helpers**

Add:

```python
build_retry_message(score) -> str
wilson_interval(passed, total) -> tuple[float, float]
describe(values) -> dict[str, float]
summarize_evaluation(payload) -> dict[str, object]
sha256_file(path) -> str
```

`describe()` must return count, mean, median, standard deviation, minimum, maximum, p50, p90, p95 and p99.

- [ ] **Step 13: Run all scorer tests**

Run the focused test file. Expected: all case, structured, instruction, tool, retry and aggregate tests pass.

### Task 2: Build and freeze 120 cases

**Files:**
- Create: `experiments/mlx-qwen-tps/build_tool_eval_cases.py`
- Create: `experiments/mlx-qwen-tps/tool_eval_cases.jsonl`
- Create: `experiments/mlx-qwen-tps/tool_eval_fillers.json`
- Modify: `experiments/mlx-qwen-tps/tests/test_tool_eval_lib.py`

- [ ] **Step 1: Write failing builder-distribution tests**

Import `build_cases()` and assert 120 cases, 40 per track, 30 per token bucket, 10 per track and bucket, 24 required tool calls and 16 no-call cases. Assert unique IDs, non-sensitive values and byte-for-byte deterministic output.

- [ ] **Step 2: Run the builder tests and confirm failure**

Expected: missing `build_tool_eval_cases` module.

- [ ] **Step 3: Implement the explicit case builder**

Structured cases must rotate through flat objects, nested objects, arrays, enums, integer ranges and boolean fields. Instruction cases must rotate through exact text, exact lines, word count, required and forbidden text, ordered text and source-precedence checks. Tool cases must use a 6-tool read-only registry with typed and optional arguments, plausible distractor tools and deterministic mock results.

- [ ] **Step 4: Add inert fillers and builder check mode**

Store fixed synthetic reference lines that contain no imperative verbs, tool names, case IDs or gold values. Support exclusive output creation and canonical-byte `--check` mode.

- [ ] **Step 5: Generate the bundle and rerun tests**

Expected: exactly 120 valid JSONL records and zero builder drift.

### Task 3: Add exact JSON Schema dependencies

**Files:**
- Modify: `experiments/mlx-qwen-tps/requirements.txt`
- Modify: `experiments/mlx-qwen-tps/requirements-lock.txt`

- [ ] **Step 1: Add `jsonschema==4.25.1` as a direct dependency**

Install it only in the repository `.venv`. Record every resolved transitive dependency at its exact installed version in the lock file.

- [ ] **Step 2: Verify the lock matches the environment**

Compare sorted `pip freeze --all` output with non-comment lock lines. Expected: no diff.

### Task 4: Add host and process telemetry to supervision

**Files:**
- Modify: `experiments/mlx-qwen-tps/benchlib.py`
- Modify: `experiments/mlx-qwen-tps/bench.py`
- Modify: `experiments/mlx-qwen-tps/tests/test_benchlib.py`

- [ ] **Step 1: Write failing telemetry parser tests**

Add fixtures for `vm_stat`, `ps -o rss=,vsz=,%cpu=` and macOS size strings. Test page-size conversion, compression/swap deltas, RSS and VSZ bytes, CPU percentage and `K`, `M`, `G` values.

- [ ] **Step 2: Run the tests and confirm missing helper failures**

Expected: imports for `parse_vm_stat`, `parse_process_snapshot` and `parse_size_bytes` fail.

- [ ] **Step 3: Implement pure parsers**

Reject missing, negative or non-finite values. Keep raw counters and derive byte values using the reported page size.

- [ ] **Step 4: Write a failing optional-telemetry supervisor test**

Mock read-only commands and assert `supervise(..., capture_host_metrics=True)` returns process maxima, initial/final virtual-memory counters, deltas, thermal text, power text, sample count and telemetry errors. Confirm the default `False` path preserves existing behaviour.

- [ ] **Step 5: Implement optional telemetry capture**

Sample child RSS, VSZ and CPU on every safety poll. Capture `vm_stat`, `pmset -g therm` and `pmset -g batt` before and after the child. Record optional telemetry failures without hiding essential memory-pressure or swap-monitoring failures.

- [ ] **Step 6: Run the full existing test suite**

Expected: all old safety tests and new telemetry tests pass.

### Task 5: Build the serial MLX evaluation worker

**Files:**
- Create: `experiments/mlx-qwen-tps/tool_eval_worker.py`
- Modify: `experiments/mlx-qwen-tps/tool_eval_lib.py`
- Modify: `experiments/mlx-qwen-tps/tests/test_tool_eval_lib.py`

- [ ] **Step 1: Write failing strict-envelope and render-bucket tests**

Use a fake tokenizer. Require exact `<tool_call>...</tool_call>` extraction, reject trailing prose and multiple envelopes, and call the supplied parser only on inner content. Require deterministic padding between the target and target plus 64 tokens; reject a final prompt over 4,160 tokens.

- [ ] **Step 2: Implement pure render and parse helpers**

Keep model imports out of `tool_eval_lib.py` so tests cannot load MLX.

- [ ] **Step 3: Implement one-attempt generation telemetry**

Use `stream_generate()` with greedy decoding. Record template and tokenisation time, TTFT, prompt tokens/TPS, prompt-to-first-token time, generated tokens/TPS, post-first-token time/TPS, inference time, total attempt time, finish reason, output characters and MLX active/cache/peak bytes.

- [ ] **Step 4: Implement the raw and one-retry state machine**

Load the model once and run one unscored warm-up. For each case, generate and score the raw response, retry once only after strict validation failure, retain raw and guarded scores separately, expose a mock result only after a valid expected call, generate one final answer and clear unused MLX cache after recording metrics.

- [ ] **Step 5: Emit one marked finite JSON payload**

Print exactly one `TOOL_EVAL_JSON=` line with settings, bundle hashes, load/warm-up metrics, all cases, attempts and scores. Use `allow_nan=False` and flush stdout.

- [ ] **Step 6: Run non-model state-machine tests**

Inject fake tokenizer/generator callbacks. Prove the raw first attempt is shared, only failure gets one retry, correct output gets none and no callable real tool exists.

### Task 6: Add the guarded parent CLI and summary builder

**Files:**
- Create: `experiments/mlx-qwen-tps/tool_eval.py`
- Create: `experiments/mlx-qwen-tps/analyze_tool_eval.py`
- Modify: `experiments/mlx-qwen-tps/tests/test_tool_eval_lib.py`

- [ ] **Step 1: Write failing payload and command tests**

Require exactly one marker, schema version, 120 cases, finite values and exact case/filler hashes. Require the public command to include the immutable revision, 600-second cap and local result path.

- [ ] **Step 2: Implement the parent CLI**

Reuse PR #1's preflight, model validation, output containment, lock, resolver, supervisor, environment capture, path redaction and exclusive JSON writer. Fix the limits at 120 cases, 256 output tokens, one retry, 10 GiB MLX memory and 600 seconds.

- [ ] **Step 3: Implement raw-result binding**

Add environment, exact command, safety/host telemetry and source hashes to the child payload. Create one immutable result under `results/raw/`.

- [ ] **Step 4: Implement the summary builder**

Validate raw schema and source hashes, call `summarize_evaluation()`, add the raw SHA-256 and write the compact summary exclusively. Refuse a mismatch.

- [ ] **Step 5: Run CLI help and all tests**

Expected: both CLIs show help without loading a model and every unit test passes.

### Task 7: Document the protocol before measurement

**Files:**
- Create: `experiments/mlx-qwen-tps/TOOL-EVALUATION.md`
- Modify: `experiments/mlx-qwen-tps/README.md`

- [ ] **Step 1: Write the runbook**

Document the use case, distribution, exact revision, native template/parser, raw/guarded protocol, deterministic scoring, metric definitions, stop conditions, commands, evidence and claim limits. State that one retry is post-generation validation, not constrained decoding.

- [ ] **Step 2: Link it from the experiment README**

Keep PR #1's conclusions unchanged and add a separate capability-evaluation section.

### Task 8: Run the guarded 120-case evaluation

**Files:**
- Create: `experiments/mlx-qwen-tps/results/raw/tool-eval-qwen35-2b-q4.json`
- Create: `experiments/mlx-qwen-tps/results/2026-08-13-m3-pro-tool-eval-summary.json`

- [ ] **Step 1: Freeze and hash inputs**

Run builder check mode, all tests, compilation, preflight and distribution checks. Record the evaluator commit before measurement.

- [ ] **Step 2: Run one serial measured evaluation**

Keep the Mac on AC power. Run no server or concurrent model. Use the exact runbook command and do not raise a safety threshold.

- [ ] **Step 3: Build the compact summary**

Run `analyze_tool_eval.py` against the raw result and fixed summary path.

- [ ] **Step 4: Verify evidence integrity**

Recompute raw, case and filler hashes. Parse every JSON/JSONL file and recompute headline scores and failure IDs from raw verdicts.

### Task 9: Write the detailed results report

**Files:**
- Create: `experiments/mlx-qwen-tps/TOOL-EVALUATION-RESULTS.md`

- [ ] **Step 1: Lead with the fitness decision**

State which predeclared gates passed and whether the guarded system is fit for this narrow workflow.

- [ ] **Step 2: Explain what helped and what did not**

Quantify retry uplift by track and failure type. Explain context, native formatting, validator feedback and mock grounding without claiming uncontrolled causation.

- [ ] **Step 3: Report all runtime and memory evidence**

Include TTFT, prompt TPS, decode TPS, total case/retry latency, load time, MLX active/cache/peak memory, child RSS/VSZ/CPU, free memory, swap growth, compression/swap deltas, power and thermal warnings. State unavailable metrics.

- [ ] **Step 4: Publish error taxonomy and training decision**

List failed IDs and counts by failure type. Recommend LoRA only if at least 5 failures share a trainable pattern.

- [ ] **Step 5: Link hashes and limitations**

Link immutable raw/summary evidence and state that this is a narrow synthetic suite.

### Task 10: Review, verify and open the stacked PR

**Files:**
- Review all files changed since `ed94b4e32ed62d0e26cdc73702280a7ca50fa122`.

- [ ] **Step 1: Dispatch independent Terra reviews**

Ask one reviewer to audit code, safety and metrics. Ask another to audit all cases, scores, arithmetic, evidence and scope.

- [ ] **Step 2: Fix critical and important findings with TDD**

Add a failing regression test before each code fix. Re-analyse evidence if scoring changes. Never rewrite raw model outputs.

- [ ] **Step 3: Run final verification**

Run the full unit suite, compilation, case-builder check, preflight, both CLI help commands, lock equality, JSON parsing, distribution checks, hash recomputation, privacy scan, process/lock scan, `git diff --check` and:

```bash
git merge-base --is-ancestor origin/feat/mlx-qwen-tps HEAD
```

- [ ] **Step 4: Commit and push once**

Batch reviewed local commits, then push `feat/mlx-tool-calling-eval` once.

- [ ] **Step 5: Open the stacked PR**

Create `Evaluate MLX Qwen structured output and tool calling` with base `feat/mlx-qwen-tps` and head `feat/mlx-tool-calling-eval`. Include motivation, protocol, hashes, results, latency/TPS, memory pressure, what helped, what did not, training decision, safety, limits and verification.

- [ ] **Step 6: Verify live stack state**

Confirm the remote head matches local HEAD, the immediate base is PR #1's branch, PR #1 is an ancestor, GitHub reports the PR mergeable and no required check is failing.
