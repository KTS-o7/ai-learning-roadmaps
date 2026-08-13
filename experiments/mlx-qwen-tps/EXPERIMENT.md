# MLX Qwen throughput experiment

Run every command from the repository root. Keep the Mac connected to power, leave the lid open and close other memory-heavy applications.

## 1. Create the local environment

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r experiments/mlx-qwen-tps/requirements-lock.txt
```

The commands install packages only inside `.venv`. The benchmark runner stores downloaded models under `experiments/mlx-qwen-tps/.cache/`.

## 2. Run the tests and preflight

```bash
.venv/bin/python -m unittest discover -s experiments/mlx-qwen-tps/tests -v
.venv/bin/python experiments/mlx-qwen-tps/bench.py preflight
```

Do not continue unless the preflight returns `"ok": true`.

## 3. Run the 2B 4-bit baseline

The released benchmark performs one unmeasured warm-up before three measured trials.

```bash
.venv/bin/python experiments/mlx-qwen-tps/bench.py run \
  --label baseline-2b-q4-p2048 \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --revision 93760be4f1f69842a46bc13dbdc0f19e291392a3 \
  --prompt-tokens 2048 \
  --generation-tokens 128 \
  --trials 3 \
  --delay 5 \
  --allow-download \
  --output experiments/mlx-qwen-tps/results/raw/baseline-2b-q4-p2048.json
```

Every command requires an immutable 40-character model commit. `--allow-download` permits that exact snapshot to be fetched; without it, the snapshot must already be in the repository-local cache.

The runner allowlists only the three model snapshots in this runbook. It also caps the timed prompt lengths at 4,096 tokens, quality output at 256 tokens and every child at 600 seconds. Extending those boundaries requires a reviewed code change.

## 4. Change one variable at a time

Use the same 2B architecture at 6-bit precision:

```bash
.venv/bin/python experiments/mlx-qwen-tps/bench.py run \
  --label 2b-q6-p2048 \
  --model mlx-community/Qwen3.5-2B-6bit \
  --revision ba2bcf03dd5b502646de7e32b003cf538f2ca4d6 \
  --prompt-tokens 2048 --generation-tokens 128 --trials 3 --delay 5 \
  --allow-download \
  --output experiments/mlx-qwen-tps/results/raw/2b-q6-p2048.json
```

Change only the starting context length:

```bash
.venv/bin/python experiments/mlx-qwen-tps/bench.py run \
  --label 2b-q4-p512 \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --revision 93760be4f1f69842a46bc13dbdc0f19e291392a3 \
  --prompt-tokens 512 --generation-tokens 128 --trials 3 --delay 5 \
  --output experiments/mlx-qwen-tps/results/raw/2b-q4-p512.json

.venv/bin/python experiments/mlx-qwen-tps/bench.py run \
  --label 2b-q4-p4096 \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --revision 93760be4f1f69842a46bc13dbdc0f19e291392a3 \
  --prompt-tokens 4096 --generation-tokens 128 --trials 3 --delay 5 \
  --output experiments/mlx-qwen-tps/results/raw/2b-q4-p4096.json
```

Measure the explicit smaller-model trade-off:

```bash
.venv/bin/python experiments/mlx-qwen-tps/bench.py run \
  --label 0p8b-q4-p2048 \
  --model mlx-community/Qwen3.5-0.8B-MLX-4bit \
  --revision 5d894f8cc4ef3e6c88537bf3746ed262f549da6a \
  --prompt-tokens 2048 --generation-tokens 128 --trials 3 --delay 5 \
  --allow-download \
  --output experiments/mlx-qwen-tps/results/raw/0p8b-q4-p2048.json
```

## 5. Keep the metrics distinct

Run the fixed quality prompts after timing. Quality generation uses normal end-of-sequence handling, non-thinking mode, a fixed seed and the same sampling settings for every model.

```bash
.venv/bin/python experiments/mlx-qwen-tps/bench.py quality \
  --label baseline-2b-q4-256 \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --revision 93760be4f1f69842a46bc13dbdc0f19e291392a3 \
  --max-tokens 256 --seed 7 \
  --output experiments/mlx-qwen-tps/results/raw/quality-baseline-2b-q4-256.json

.venv/bin/python experiments/mlx-qwen-tps/bench.py quality \
  --label 2b-q6-256 \
  --model mlx-community/Qwen3.5-2B-6bit \
  --revision ba2bcf03dd5b502646de7e32b003cf538f2ca4d6 \
  --max-tokens 256 --seed 7 \
  --output experiments/mlx-qwen-tps/results/raw/quality-2b-q6-256.json

.venv/bin/python experiments/mlx-qwen-tps/bench.py quality \
  --label 0p8b-q4-256 \
  --model mlx-community/Qwen3.5-0.8B-MLX-4bit \
  --revision 5d894f8cc4ef3e6c88537bf3746ed262f549da6a \
  --max-tokens 256 --seed 7 \
  --output experiments/mlx-qwen-tps/results/raw/quality-0p8b-q4-256.json
```

An initial 128-token quality pass truncated every Python answer. It was rejected as a test-design error and rerun at 256 tokens. Timed throughput results still use 128 generated tokens.

## 6. Interpret the metrics

Use the trial values rather than the upstream arithmetic average:

- report median `prompt_tps` as prompt-processing throughput
- report median `generation_tps` as single-stream decode throughput
- report `peak_memory_gb` as MLX peak memory, not total system memory
- report `total_time_seconds` separately

Prompt caching can improve repeated-prefix latency, but it does not increase the model's token-by-token decode rate. Batching can improve aggregate throughput, but it is not single-stream TPS. Neither belongs in the core headline.

## 7. Stop conditions

Stop the experiment if the runner reports any of these conditions:

- free system memory below 10%
- swap growth above 1 GiB during one run
- a Metal allocation error
- a hung or crashed child process
- persistent thermal slowdown or an uncomfortably hot chassis

Do not work around a stop by raising the memory limit or changing macOS settings. Record the stopped configuration as a result.

The supervisor checks memory and swap every 2 seconds and stops any child that runs for more than 600 seconds. If monitoring itself fails, it also terminates and reaps the child before reporting the error.
