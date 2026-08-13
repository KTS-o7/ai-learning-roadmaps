# Qwen3.5 2B already used the fastest tested same-model setup

The 4-bit Qwen3.5-2B baseline generated 103.060 tokens per second. The same model at 6-bit generated 74.112 tokens per second and used more memory. No tested same-model change beat the 4-bit baseline by a meaningful margin.

The Qwen3.5-0.8B model generated 204.418 tokens per second. This was 98.3% faster than the 2B baseline, but it failed three of four prompt diagnostics. It is a smaller-model trade-off, not an optimisation of the 2B model.

## Why we ran this experiment

The original idea was to start with fine-tuning. That would have mixed two questions:

- can the model learn a behaviour
- can the Mac run the model efficiently

We measured inference first. This gives us a stable baseline before training adds gradients, optimiser state and more memory pressure.

## Hypothesis

We expected 4-bit weights to decode faster and use less memory than 6-bit weights. We also expected a smaller model to increase TPS at a possible quality cost. Longer context should reduce decode TPS because the model has more state to process.

## Machine and software

- MacBook Pro `Mac15,6`
- Apple M3 Pro with 11 CPU cores
- 18 GiB unified memory
- macOS 26.5.2
- Python 3.12.1 in the repository `.venv`
- MLX 0.32.0
- MLX-LM 0.31.3
- AC power

The full resolved package list is in [environment.txt](environment.txt).

## Method

We used the released `mlx_lm.benchmark` command. It creates synthetic token IDs, disables early end-of-sequence stopping and measures a fixed number of generated tokens. This isolates throughput but does not measure answer quality.

Each timed configuration used:

- batch size one
- one unreported warm-up
- three measured trials
- 128 generated tokens
- 5 seconds between trials
- a 10 GiB MLX memory guideline
- no prompt cache
- no KV-cache quantisation
- no speculative decoding
- no fine-tuning

The parent process checked free memory and swap every 2 seconds. It would terminate and reap the child below 10% free memory, above 1 GiB swap growth, after 600 seconds or if safety monitoring failed.

The recorded runs used the first version of the wrapper: it enforced the memory and swap thresholds and captured the resolved model commits, but it did not yet enforce the 600-second timeout, fail closed on a monitoring-command error or write results with exclusive creation. Those safeguards were added after the post-run code audit. We did not rewrite or rerun the raw measurements; the runbook now reproduces them through the hardened path.

## Timed results

| Configuration | Prompt tokens | Median prompt TPS | Median generation TPS | Change from baseline | Peak MLX memory | Median total time |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B 4-bit baseline | 2,048 | 1,280.018 | 103.060 | 0% | 2.429 GB | 3.026 s |
| Qwen3.5-2B 6-bit | 2,048 | 1,235.707 | 74.112 | -28.09% | 2.891 GB | 3.586 s |
| Qwen3.5-2B 4-bit, short context | 512 | 1,168.317 | 103.711 | +0.63% | 1.923 GB | 1.861 s |
| Qwen3.5-2B 4-bit, longer context | 4,096 | 1,278.591 | 100.115 | -2.86% | 2.498 GB | 4.686 s |
| Qwen3.5-0.8B 4-bit | 2,048 | 2,834.493 | 204.418 | +98.35% | 1.886 GB | 1.535 s |

The 0.63% result at 512 prompt tokens is inside the observed run-to-run range. We do not treat it as a real optimisation. The 4,096-token result shows the expected context cost.

## Quality observations

We used four fixed prompts after timing. They checked a factual explanation, Python code, exact formatting and retrieval from supplied context. Generation used non-thinking mode, seed 7, temperature 0.7, top-p 0.8 and top-k 20.

The first quality pass allowed 128 tokens. Every Python response was truncated, so we rejected that pass as a test-design error and reran at 256 tokens.

| Model | Passed | Partial | Failed | Main observation |
|---|---:|---:|---:|---|
| Qwen3.5-2B 4-bit | 3 | 1 | 0 | Valid code, exact format and retrieval. The factual answer omitted parallel prompt processing. |
| Qwen3.5-2B 6-bit | 3 | 1 | 0 | Same qualitative result as 4-bit. |
| Qwen3.5-0.8B 4-bit | 1 | 0 | 3 | Wrong input validation, broken exact format and an inaccurate factual explanation. |

This is a small diagnostic set, not a model evaluation. It is enough to reject the 0.8B model as a drop-in replacement for this experiment.

## Safety result

No run crossed a stop threshold.

- lowest observed free memory: 28%
- largest swap growth during one run: 580,061,757 bytes, about 0.54 GiB
- largest median peak MLX memory: 2.891 GB
- maximum concurrent model processes: one
- system or wired-memory changes: zero

## What we learned

The current 2B 4-bit conversion is the best tested choice for this Mac. Raising weight precision to 6-bit reduced decode TPS by 28.1% and added 0.462 GB peak MLX memory without improving this small quality check.

Model size was the strongest throughput control. The 0.8B model nearly doubled decode TPS and more than doubled prompt TPS, but the output regression was obvious.

Prompt TPS and generation TPS answer different questions. The official benchmark showed high prompt throughput because prompt work is parallel. Decode remained much lower because generation is sequential.

Fine-tuning would not solve TPS. It changes model behaviour and adds training cost. We should only attempt QLoRA after choosing a task, dataset and evaluation that justify that cost.

## Limits

- three measured trials are enough for this first lab, not for publication-quality claims
- the configurations ran sequentially rather than in a thermally balanced alternating order
- synthetic tokens measure throughput but do not represent a chat workload
- the quality set contains only four prompts and manual checks
- prompt caching and batching were excluded because they change TTFT and aggregate throughput, not single-stream decode TPS
- the 4-bit and 6-bit repositories are separate conversions and may differ in conversion details beyond bit width

## Evidence and reproduction

The checked-in [summary JSON](results/2026-08-13-m3-pro-summary.json) contains model revisions, medians, variability, percentage changes, per-prompt decisions and SHA-256 hashes. The raw benchmark and quality JSON files used by the report are under `results/raw/`.

Use [the runbook](EXPERIMENT.md) to reproduce the environment, safety preflight and every command.

## Next experiment

Measure prompt-cache reuse as a separate TTFT experiment if repeated long prefixes matter. Keep it out of the decode-TPS headline. Only then design a small QLoRA experiment with a task-specific dataset and held-out evaluation.
