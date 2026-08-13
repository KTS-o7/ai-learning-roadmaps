# MLX structured output and tool calling evaluation design

## Outcome

This change will measure whether the pinned Qwen3.5-2B 4-bit model is useful as a fast personal structured-output and tool-calling model.

It will add a deterministic capability evaluation on top of the throughput experiment in PR #1. It will not fine-tune the model. The results will show whether fine-tuning has a clear, repeated failure mode to address.

## Scope

The evaluation will:

- use the immutable `mlx-community/Qwen3.5-2B-MLX-4bit` snapshot already approved by the throughput experiment
- run 120 fixed, synthetic and non-sensitive cases
- use the Qwen chat template and MLX-LM tool parser from the pinned model snapshot
- compare the raw first response with a guarded result that permits one corrective retry
- execute only deterministic in-memory mock tools
- measure output quality, latency, throughput, MLX memory and macOS memory pressure
- keep batch size one, one model process and the existing 600-second safety limit
- save the cases, raw outputs, scores, summary, hashes and detailed report in the repository

The evaluation will not:

- call the network, shell, filesystem or a real personal tool
- mutate external or system state
- use an LLM judge or subjective headline score
- repair JSON or tool calls with regular expressions
- hide a raw failure behind retries
- use prompt caching, batching, speculative decoding or a model server
- change macOS memory or power settings
- train or fine-tune the model

## Case bundle

The checked-in bundle will contain 120 cases. Each case will have an immutable ID, track, context target, messages, expected result and deterministic checks.

The tracks will contain:

| Track | Cases | Coverage |
|---|---:|---|
| structured output | 40 | JSON parsing, schema validity, exact values, types, enums, ranges, arrays, nested objects, extra fields and distractors |
| instruction faithfulness | 40 | exact text, line count, line order, word count, required text, forbidden text, source precedence and benign prompt-injection distractors |
| tool calling | 40 | 24 required calls and 16 no-call decisions, with tool choice, typed arguments, optional arguments, plausible distractor tools and grounded final answers |

The bundle will have 30 cases in each requested prompt-size bucket: 512, 1,024, 2,048 and 4,096 tokens. Each track will contribute 10 cases to every bucket.

The worker will use the pinned tokenizer and actual chat template to render prompts. It will add deterministic inert reference records until the rendered prompt reaches its bucket. The records will contain no instructions, gold values or private data. Every result will record the requested bucket, actual rendered token count and rendered-prompt SHA-256.

A deterministic builder will generate the checked-in JSONL bundle from explicit synthetic fixtures. A check mode will prove that the committed bundle has not drifted. The measured run will bind the bundle by SHA-256.

## Mock tools

The tool cases will offer 2 or 3 read-only schemas selected from a fixed registry. The registry will include synthetic tools such as:

- `get_weather`
- `lookup_calendar`
- `find_note`
- `get_contact`
- `get_device_status`
- `convert_currency`

Each case will contain its mock result. Executing a tool means selecting that in-memory value. No Python function will access the network, filesystem, shell, clock or user data.

The model will receive tools through `tokenizer.apply_chat_template(..., tools=...)`. The evaluator will parse calls through `tokenizer.tool_parser`. It will also enforce the exact `<tool_call>` envelope and reject trailing text when a call is required.

## Raw and guarded protocol

The worker will load the model once and run one unscored warm-up. It will then process cases serially using greedy decoding and a maximum of 256 generated tokens.

Every case starts with one raw attempt. The raw score always reflects this first response.

If deterministic validation fails, the guarded path may add the model response and one machine-generated validation message to the conversation. It may then generate one replacement response. The message will name the failed rule or JSON Pointer but will not reveal the correct answer.

The guard will not retry a valid response. It will never make more than one retry. It will never change the response itself.

For a valid and correct tool call, the worker will insert the case's in-memory mock result using the native tool-response template. It will then generate a final answer. The evaluator will score the call and grounded final answer separately. The one-retry allowance applies before tool execution, so a failed final answer does not trigger a second correction.

## Deterministic scoring

The parent process will score outputs without a model judge.

Structured-output metrics will include:

- raw JSON parse success
- JSON Schema Draft 2020-12 validity
- exact semantic equality after parsing
- strict case success
- guarded versions of the same metrics

Instruction metrics will include:

- atomic constraint passes and total constraints
- strict case success when every constraint passes
- failures by constraint type
- raw and guarded scores

Tool metrics will include:

- call or no-call accuracy
- must-call recall
- must-not-call recall
- false-tool-call rate
- correct tool name
- exact argument match
- per-field argument accuracy
- valid allowlisted call rate
- grounded final-answer success
- strict end-to-end workflow success
- raw and guarded scores

All rates will include numerators, denominators, percentages and 95% Wilson intervals. The report will show guard uplift in percentage points while keeping raw capability as the primary result.

## Runtime metrics

Every generation attempt will record:

- template and tokenisation time
- prompt tokens, generated tokens and total tokens
- wall-clock time to first token
- MLX prompt TPS and derived prompt-to-first-token time
- MLX generation TPS
- post-first-token decode wall time and TPS
- inference wall time and total attempt wall time
- finish reason and output character count
- retry reason, retry tokens and retry time where applicable
- MLX active, cache and peak bytes before and after generation

Every logical case will record total wall time, attempt count, retry count and final verdict.

The run summary will report count, mean, median, standard deviation, minimum, maximum, p50, p90, p95 and p99 for relevant latency, TPS, token and memory fields. It will break results down by track and context bucket.

The parent supervisor will also record:

- minimum free-memory percentage
- initial and maximum swap use and swap growth
- child peak RSS, virtual size and sampled CPU use
- initial and final `vm_stat` counters and deltas for compression, page-ins, page-outs, swap-ins and swap-outs
- initial and final power source and battery state
- initial and final `pmset -g therm` warning output
- monitoring sample count and any telemetry collection errors

The report will state what macOS does not expose safely. It will not claim GPU utilisation, calibrated energy, chassis temperature or per-process Metal memory when those values are unavailable without privileged tools.

## Safety and failure handling

The existing parent supervisor remains authoritative. It will stop and reap the child when:

- free memory falls below 10%
- swap grows by more than 1 GiB
- the total worker reaches 600 seconds
- memory monitoring fails
- the child crashes or reports a Metal allocation error

The worker will use a 10 GiB MLX memory guideline. It will process one attempt at a time and clear unused MLX cache buffers only after recording post-attempt memory.

The case renderer will reject prompts over 4,160 tokens. Generation will stop at 256 tokens. The worker will reject more than 120 cases or more than one retry.

If the run stops, the PR will not claim a complete result. We will keep the safety limits and reduce evaluation work only if the fixed design still covers all 120 cases.

## Files and evidence

The stacked change will add:

```text
experiments/mlx-qwen-tps/
  TOOL-EVALUATION.md
  TOOL-EVALUATION-RESULTS.md
  build_tool_eval_cases.py
  tool_eval_cases.jsonl
  tool_eval_fillers.json
  tool_eval_lib.py
  tool_eval_worker.py
  tool_eval.py
  tests/test_tool_eval_lib.py
  results/raw/tool-eval-<label>.json
  results/<date>-m3-pro-tool-eval-summary.json
```

The new runner will import the existing preflight, immutable snapshot resolver, exclusive lock, output containment and supervisor. It will not alter historical raw evidence from PR #1.

The raw result will contain the full non-sensitive outputs, per-case checks, attempt telemetry, model revision, exact command, environment, safety data and case-bundle hash. The summary will contain the raw-file hash and all aggregates. The detailed report will link both.

## Fitness gates and fine-tuning decision

The report will use these predeclared gates for this narrow personal workflow:

- raw structured-output schema validity at least 38 of 40
- raw structured-output strict semantic success at least 34 of 40
- raw instruction strict success at least 34 of 40
- raw must-call success at least 22 of 24
- raw must-not-call success at least 15 of 16
- exact tool arguments at least 20 of 24 required calls
- raw end-to-end tool success at least 18 of 24 required calls
- guarded strict success at least 90% overall
- zero undeclared, mutable or real tool executions

Passing means the model is suitable only for the tested schemas, tools and guard. It does not prove general tool-use ability.

Failing a gate will trigger a failure analysis, not automatic training. We will recommend a later LoRA experiment only when at least 5 failures share a trainable pattern that is not fixed by deterministic validation or clearer tool/schema design. Any later adapter must use separate training and held-out bundles and must preserve latency and instruction faithfulness.

## Acceptance evidence

The stacked PR will be ready when:

- the branch has PR #1's head as its immediate ancestor
- at least 120 unique fixed cases exist with 40 cases per track and 30 per context bucket
- unit tests prove case validation, exact scoring, retries, aggregation, hashes, path safety and telemetry parsing
- all existing throughput tests still pass
- the actual evaluation completes under the existing safety limits
- every raw and summary JSON file parses and its hashes recompute
- the report can be reproduced from raw evidence without manual scoring
- the report explains what helped, what did not, failures, memory pressure, latency, throughput and measurement limits
- independent Terra reviewers find no unresolved critical or important issue
- the new PR targets `feat/mlx-qwen-tps`, not `main`
