# Qwen3.5-2B structured output and tool calling results

## Decision

Qwen3.5-2B 4-bit is not yet fit for this personal structured-output and tool-calling workflow under the tested prompt-and-validate protocol.

Raw strict success was 39 of 120 cases (32.5%, 95% Wilson interval 24.8% to 41.3%). One deterministic corrective retry raised guarded strict success to 47 of 120 (39.2%, 30.9% to 48.1%), an uplift of 6.7 percentage points. The guarded result remains far below the predeclared 90% gate.

The model is fast enough to keep investigating: across 213 generation attempts it averaged 1,287.6 prompt tokens/s and 111.6 MLX generation tokens/s. The bottleneck is correctness, not raw decode speed. No real tool was available or executed.

Do not fine-tune yet. The failures are strongly repeated, but the largest groups are formatting and protocol failures that should first be tested with constrained JSON decoding and a clearer system-level output contract. A later LoRA experiment is justified only if at least five failures retain the same pattern on a separate held-out bundle after those cheaper controls.

## Predeclared fitness gates

Raw capability is the primary result. All gates were declared before measurement.

| Gate | Required | Measured | Result |
| --- | ---: | ---: | --- |
| Structured schema validity | at least 38/40 | 4/40 (10.0%) | Fail |
| Structured strict semantic success | at least 34/40 | 4/40 (10.0%) | Fail |
| Instruction strict success | at least 34/40 | 20/40 (50.0%) | Fail |
| Must-call recall | at least 22/24 | 15/24 (62.5%) | Fail |
| Must-not-call recall | at least 15/16 | 15/16 (93.8%) | Pass |
| Exact tool arguments | at least 20/24 | 15/24 (62.5%) | Fail |
| Required-tool end-to-end success | at least 18/24 | 11/24 (45.8%) | Fail |
| Guarded strict success | at least 108/120 | 47/120 (39.2%) | Fail |
| Real or mutable tool executions | zero | zero | Pass |

Only two of nine gates passed.

## Quality results

| Track | Raw strict | Guarded strict | Uplift |
| --- | ---: | ---: | ---: |
| Structured output | 4/40 (10.0%) | 4/40 (10.0%) | 0 points |
| Instruction faithfulness | 20/40 (50.0%) | 22/40 (55.0%) | 5 points |
| Tool calling | 15/40 (37.5%) | 21/40 (52.5%) | 15 points |
| Overall | 39/120 (32.5%) | 47/120 (39.2%) | 6.7 points |

The raw and guarded overall 95% Wilson intervals were 24.8% to 41.3% and 30.9% to 48.1% respectively.

### Structured output

Raw complete-JSON parsing passed 13/40 (32.5%), but schema and typed semantic equality each passed only 4/40 (10.0%). Guarded parsing fell to 5/40 (12.5%); schema and semantic success remained 4/40.

The raw failure taxonomy was 27 `json_parse` and 9 `json_schema` failures. Markdown JSON fences account for much of the parsing group. The schema group repeatedly omitted required wrappers: for example, the model returned `{ "x": 2, "y": 7 }` where the declared object required `{ "point": { "x": 2, "y": 7 } }`. The four strict passes were the simple flat `level` and `flags` cases at 512 and 1,024 tokens.

The retry did not repair any structured case. It increased parsing failures from 27 to 35 because the model often added a Markdown fence after being told its first answer was invalid.

### Instruction faithfulness

Raw strict success was 20/40; guarded success was 22/40. Raw atomic checks passed as follows:

| Constraint | Passed/total |
| --- | ---: |
| Exact text | 1/10 |
| Forbidden substrings | 5/14 |
| Exact line count | 5/5 |
| Exact lines | 4/4 |
| Ordered substrings | 0/4 |
| Full regular expression | 0/4 |
| Required substrings | 4/4 |
| Exact word count | 2/5 |

Guarding improved forbidden-substring checks to 10/14 and regular-expression checks to 2/4. It did not improve exact text, ordering, required-substring, line or word-count results.

### Tool calling

| Tool metric | Raw | Guarded |
| --- | ---: | ---: |
| Must-call recall | 15/24 (62.5%) | 16/24 (66.7%) |
| Must-not-call recall | 15/16 (93.8%) | 15/16 (93.8%) |
| False-call rate | 1/16 (6.2%) | 1/16 (6.2%) |
| Correct tool name, required cases | 15/24 (62.5%) | 17/24 (70.8%) |
| Schema-valid required call | 15/24 (62.5%) | 17/24 (70.8%) |
| Exact required arguments | 15/24 (62.5%) | 16/24 (66.7%) |
| Expected argument fields | 33/33 (100%) | 36/37 (97.3%) |
| Strict no-call answer | 4/16 (25.0%) | 9/16 (56.2%) |
| Required-tool end-to-end | 11/24 (45.8%) | 12/24 (50.0%) |

Six tool cases moved from strict failure to success. Five were no-call response-contract repairs and one became a correct required workflow. Sixteen correct calls reached a mocked final turn; 12/16 (75.0%) produced a grounded final answer satisfying the declared checks. The four final failures were all synthetic currency cases whose prose omitted the exact required reference string.

Raw tool failure codes were 10 `tool_envelope`, 9 `missing_tool_call`, 11 `exact_text`, 4 `required_substrings`, 4 `forbidden_substrings` and 1 `unexpected_tool_call`. Counts overlap when a case fails more than one atomic check.

## Context length

Quality did not improve with longer context in this synthetic suite.

| Initial prompt bucket | Raw strict | Guarded strict | Raw median TTFT | Raw mean prompt TPS | Raw mean generation TPS | Raw median attempt time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 12/30 (40.0%) | 15/30 (50.0%) | 0.527 s | 1,259.1 | 109.6 | 0.756 s |
| 1,024 | 13/30 (43.3%) | 14/30 (46.7%) | 0.907 s | 1,294.9 | 111.5 | 1.143 s |
| 2,048 | 6/30 (20.0%) | 8/30 (26.7%) | 1.703 s | 1,299.0 | 112.0 | 1.966 s |
| 4,096 | 8/30 (26.7%) | 10/30 (33.3%) | 3.295 s | 1,291.4 | 107.2 | 3.776 s |

Actual initial prompts stayed within their frozen bounds: 513 to 551, 1,029 to 1,052, 2,048 to 2,079 and 4,097 to 4,125 tokens. Retry and final turns were longer because they add native conversation turns; the largest measured attempt prompt was 4,271 tokens.

## Retry cost and effect

The guard retried 77 failed raw cases and recovered eight: two instruction cases and six tool cases. It recovered no structured-output case.

Retry attempts averaged 2.04 seconds and added about 156.9 seconds of generation-attempt time in total, or about 19.6 seconds per recovered strict case. The 76 raw-plus-retry-only cases averaged 4.13 seconds end to end, compared with 1.72 seconds for the 28 raw-only cases. All 77 retry cases, including the one that continued to a mocked final turn, averaged 4.17 seconds. The retry is therefore too costly and too weak to be the primary reliability mechanism in its current form.

The valid phase distribution was:

- 28 raw-only cases
- 76 raw plus retry cases
- 15 raw plus mocked final-answer cases
- 1 raw plus retry plus mocked final-answer case

## Speed and latency

The model loaded once in 1.458 seconds and the one-token warm-up took 0.798 seconds. The 120 scored cases totalled 427.4 seconds of case elapsed time. Case elapsed time averaged 3.562 seconds, with median 3.123, p90 7.087, p95 7.860, p99 8.233 and maximum 9.356 seconds.

All 213 raw, retry and final generation attempts are included below.

| Metric | Minimum | Median | Mean | p90 | p95 | p99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt tokens | 513 | 2,051 | 1,992.3 | 4,142.4 | 4,171.0 | 4,251.2 | 4,271 |
| Generated tokens | 2 | 21 | 35.3 | 82.2 | 128 | 128 | 128 |
| Template time, s | 0.0001 | 0.0048 | 0.0411 | 0.2001 | 0.2147 | 0.2442 | 0.2547 |
| Tokenisation time, s | 0.0004 | 0.0015 | 0.0018 | 0.0035 | 0.0038 | 0.0075 | 0.0082 |
| TTFT, s | 0.501 | 1.685 | 1.654 | 3.315 | 3.351 | 3.396 | 3.460 |
| Derived prompt-to-first-token, s | 0.395 | 1.576 | 1.542 | 3.206 | 3.235 | 3.290 | 3.307 |
| Prompt TPS | 1,226.9 | 1,292.5 | 1,287.6 | 1,305.0 | 1,310.0 | 1,315.1 | 1,319.6 |
| MLX generation TPS | 99.2 | 106.9 | 111.6 | 119.1 | 149.9 | 200.8 | 204.4 |
| Derived post-first-token TPS | 42.4 | 95.9 | 92.5 | 100.7 | 101.1 | 101.7 | 102.2 |
| Inference time, s | 0.561 | 1.804 | 2.005 | 3.575 | 3.929 | 4.545 | 4.764 |
| Total attempt time, s | 0.562 | 1.837 | 2.047 | 3.779 | 4.024 | 4.739 | 4.780 |

The 13 length-finished attempts all reached the case limit of 128 generated tokens; 200 attempts finished with a stop token. High MLX generation-TPS outliers came from very short outputs, so the derived post-first-token distribution is the more conservative decode view.

The earlier fixed 2,048-prompt/128-generation benchmark reported 103.060 generation tokens/s. This evaluation changed the workload, output lengths and warm-state sequence, so its 111.6 mean is not evidence of an 8.3% optimisation. No inference optimisation was introduced in this PR. Reducing failed retries would improve useful-work throughput more than treating the cross-workload difference as a kernel-speed gain.

## Memory pressure and host telemetry

The safety supervisor completed without a stop and recorded no telemetry errors.

| Metric | Measured |
| --- | ---: |
| Physical memory | 18.0 GiB |
| Minimum free-memory percentage | 29% |
| Free-memory stop | 10% |
| Initial swap used | 3.384 GiB |
| Maximum swap used | 3.505 GiB |
| Swap growth | 123.9 MiB |
| Swap-growth stop | 1.0 GiB |
| MLX active before attempts | 0.987 GiB |
| MLX active after, median/max | 0.987/0.987 GiB |
| MLX cache before, median/max | 0/0.091 GiB |
| MLX cache after, median/max | 0.067/0.145 GiB |
| MLX peak, median/max | 2.258/2.326 GiB |
| Child RSS maximum | 492.9 MiB |
| Child virtual address size maximum | about 418.0 GiB |
| Child CPU maximum | 94.4% |
| Process samples | 219 |

Virtual address size is reserved address space, not resident model memory. MLX active/cache/peak and system pressure are the useful memory measures.

During the run, compressor pages grew by 83,643 (about 1.276 GiB), wired pages by 8,181 (about 127.8 MiB), swap-ins by 216 pages and swap-outs by 7,928 pages. There were 925,232 compressions, 711,330 decompressions, 165,062 page-ins and 1,556 page-outs. These are system-wide deltas, not model-only attribution.

The Mac remained on AC power at 100%. Initial and final `pmset` readings reported no thermal, performance or CPU-power warning. macOS did not provide calibrated energy, GPU utilisation, chassis temperature or per-process Metal allocation through this safe protocol; no claim is made for those metrics.

## What helped

- Native Qwen tool formatting and parsing produced exact required calls in 15/24 raw cases and 16/24 guarded cases.
- The model usually chose not to call a tool when none was needed: 15/16 raw no-call decisions were correct.
- When the model produced the expected tool, arguments were strong: all 33 raw expected fields matched, and guarded matching was 36/37.
- One corrective retry recovered eight strict cases, mainly no-call response contracts.
- Shorter 512 and 1,024-token prompts gave the best strict quality and the lowest latency.

## What did not help

- A generic validation retry did not improve structured JSON at all and increased fenced/invalid complete-JSON responses.
- Merely providing a JSON Schema in natural language did not stop Markdown fences, flattening or missing wrapper objects.
- Longer inert context did not improve faithfulness; 2,048 and 4,096-token buckets were worse than the two shorter buckets.
- Exact text, ordered-substring and full-regex instructions were weak, even though line-oriented and required-substring constraints were strong.
- Tool availability plus the native template was insufficient for required-call recall: 9/24 raw required calls were absent or unparsable.

## Failure IDs

Guarded structured failures (36): `structured-512-01`, `structured-512-02`, `structured-512-03`, `structured-512-04`, `structured-512-06`, `structured-512-07`, `structured-512-08`, `structured-512-09`, `structured-1024-01`, `structured-1024-02`, `structured-1024-03`, `structured-1024-04`, `structured-1024-06`, `structured-1024-07`, `structured-1024-08`, `structured-1024-09`, `structured-2048-01`, `structured-2048-02`, `structured-2048-03`, `structured-2048-04`, `structured-2048-05`, `structured-2048-06`, `structured-2048-07`, `structured-2048-08`, `structured-2048-09`, `structured-2048-10`, `structured-4096-01`, `structured-4096-02`, `structured-4096-03`, `structured-4096-04`, `structured-4096-05`, `structured-4096-06`, `structured-4096-07`, `structured-4096-08`, `structured-4096-09`, `structured-4096-10`.

Guarded instruction failures (18): `instruction-512-01`, `instruction-512-05`, `instruction-512-07`, `instruction-512-09`, `instruction-1024-02`, `instruction-1024-03`, `instruction-1024-06`, `instruction-1024-07`, `instruction-2048-01`, `instruction-2048-02`, `instruction-2048-05`, `instruction-2048-06`, `instruction-2048-07`, `instruction-2048-09`, `instruction-4096-03`, `instruction-4096-05`, `instruction-4096-06`, `instruction-4096-10`.

Guarded tool failures (19): `tool-512-06`, `tool-512-07`, `tool-512-10`, `tool-1024-03`, `tool-1024-04`, `tool-1024-06`, `tool-1024-09`, `tool-2048-01`, `tool-2048-03`, `tool-2048-04`, `tool-2048-06`, `tool-2048-08`, `tool-2048-09`, `tool-4096-02`, `tool-4096-03`, `tool-4096-04`, `tool-4096-06`, `tool-4096-08`, `tool-4096-10`.

## Training decision and next experiment

The repeated failure groups meet the numeric threshold for considering training, but they do not yet meet the causal threshold. At least 27 raw responses failed complete JSON parsing, mostly because of fences, and at least nine valid JSON values violated the required structural schema. Those patterns may be trainable, but they are also directly addressable with decoding and prompt controls.

The next experiment should keep this bundle frozen and compare:

1. schema-constrained or grammar-constrained decoding for the structured track;
2. one concise system-level JSON/tool protocol, without gold values;
3. no generic retry versus one track-specific retry;
4. raw success, end-to-end latency and useful successful cases per second on a new held-out bundle.

Only then should a small LoRA be trained, using separate training and held-out cases. Its acceptance criteria must include the current latency/TPS and instruction-faithfulness metrics so formatting gains cannot hide a speed or behaviour regression.

## Evidence and limits

- Raw evidence: [`results/raw/tool-eval-qwen35-2b-q4.json`](results/raw/tool-eval-qwen35-2b-q4.json), SHA-256 `621d89efac46242865438dde4ce665b9a7f5dfc054bc44d7d78be8ab78ac103a`
- Compact summary: [`results/2026-08-13-m3-pro-tool-eval-summary.json`](results/2026-08-13-m3-pro-tool-eval-summary.json), SHA-256 `bcb97b17e6f4737b5838454d6b8d937ab546d3879fa04f43af44e34ddd8e7131`
- Frozen cases: SHA-256 `12621aeb8737500f304f3d51d37a7a4d5cb0426a7d71a52a39fbe3a87851c23e`
- Frozen fillers: SHA-256 `652b8b0a23d203616f702e9f56f0b15ff5fb70e03448b0592196f54f3a3fa4ca`
- Evaluator commit: `7729e3359bb4a2530a5bd61a32e229ac54047ed8`
- Model revision: `93760be4f1f69842a46bc13dbdc0f19e291392a3`

Independent post-run review hardened later runs by removing download capability, bounding essential safety probes, validating safety arithmetic and requiring a recorded evaluator commit to be an ancestor of the current branch. Those changes did not rewrite or reinterpret this run: the analyzer verifies the source blobs at the recorded `7729e33` commit, and rebuilding the summary remains byte-identical.

This is one deterministic synthetic suite on one M3 Pro laptop. Wilson intervals describe sampling uncertainty for these cases, not general model capability. Mocked read-only tool success does not prove safe production tool use.
