# MLX Qwen throughput on Apple Silicon

This experiment measures what improves local Qwen3.5 inference throughput before we attempt fine-tuning.

The measured 2B 4-bit baseline reached 103.060 generation tokens per second. The 6-bit version was slower. A 0.8B model nearly doubled TPS but failed three of four prompt diagnostics. See [the full results](RESULTS.md).

The baseline is `mlx-community/Qwen3.5-2B-MLX-4bit`. It is a 4-bit MLX conversion of the official Qwen3.5-2B model. The runner uses the official `mlx_lm.benchmark` implementation with 2,048 prompt tokens, 128 generated tokens and batch size one.

## What this experiment answers

The experiment keeps four questions separate:

- how many prompt tokens the model processes each second
- how many tokens the model generates each second after prompt processing
- how much peak MLX memory the run reports
- whether a faster configuration changes output quality in obvious ways

It compares:

- 4-bit and 6-bit weights for the same 2B model
- 512, 2,048 and 4,096 prompt-token contexts for the 4-bit 2B model
- the 2B baseline with a 0.8B model from the same Qwen3.5 generation

The 0.8B comparison is a model-size trade-off. It is not a free optimisation of the 2B model.

## Safety boundary

This is an 18 GB M3 Pro laptop experiment. The runner:

- creates no more than one model process
- sets a 10 GiB MLX memory guideline inside that process
- checks memory pressure and swap every 2 seconds
- stops if free memory falls below 10%
- stops if swap grows by more than 1 GiB from the start of that run
- stops and reaps a child after a 600-second limit or any monitoring failure
- requires an immutable model commit SHA for every run
- accepts only the three reviewed Qwen3.5 snapshots under 3B parameters
- keeps the Python environment and model cache inside the repository worktree

The experiment does not fine-tune, run a model server, use `sudo`, call `sysctl` to change settings or raise the wired-memory limit.

The MLX memory API is a guideline, not a strict operating-system quota. The parent process provides the second safety layer by monitoring the Mac and terminating the child when a stop condition is met.

## Run the experiment

Follow [the experiment runbook](EXPERIMENT.md). Read [the measured results](RESULTS.md) after the run.

## Capability evaluation

The throughput result is not enough to decide whether this model is useful for structured personal workflows. [The structured-output and mocked-tool evaluation protocol](TOOL-EVALUATION.md) adds a fixed 120-case, serial, safety-guarded assessment without changing the measured throughput conclusions above. [The measured capability results](TOOL-EVALUATION-RESULTS.md) show that the model is fast but does not yet meet the declared structured-output and tool-workflow quality gates.

## Sources

- [MLX-LM benchmark command and published metrics](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/BENCHMARKS.md)
- [MLX-LM 0.31.3 benchmark implementation](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/benchmark.py)
- [Qwen3.5-2B official model card](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Qwen3.5-2B MLX 4-bit model card](https://huggingface.co/mlx-community/Qwen3.5-2B-MLX-4bit)
- [MLX memory-limit API](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_memory_limit.html)
