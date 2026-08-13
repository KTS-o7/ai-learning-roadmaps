# MLX Qwen TPS experiment implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a safe, reproducible MLX inference experiment that measures and explains Qwen3.5 throughput on an 18 GB M3 Pro without fine-tuning or changing system settings.

**Architecture:** Keep the experiment separate from the 12-week H100 sequence under `experiments/mlx-qwen-tps/`. A dependency-free library parses official `mlx_lm.benchmark` output, calculates statistics and evaluates Mac safety snapshots. A parent CLI supervises one child process at a time; the child sets the MLX memory guideline before calling the released benchmark. Real trial data and quality samples feed a checked-in report.

**Tech Stack:** Python 3.12 standard library, `mlx==0.32.0`, `mlx-lm==0.31.3`, Hugging Face model snapshots, `unittest`, Markdown and JSON.

---

### Task 1: Add the experiment structure

**Files:**
- Modify: `README.md`
- Modify: `.gitignore`
- Create: `experiments/mlx-qwen-tps/README.md`
- Create: `experiments/mlx-qwen-tps/EXPERIMENT.md`
- Create: `experiments/mlx-qwen-tps/requirements.txt`
- Create: `experiments/mlx-qwen-tps/requirements-lock.txt`
- Create: `experiments/mlx-qwen-tps/prompts.jsonl`

- [ ] **Step 1: Link the side experiment without replacing roadmap Week 2**

Add a short `Side experiments` section to the root README. State that this Apple Silicon lab is separate from the H100 sequence.

- [ ] **Step 2: Pin the direct dependencies**

Create `requirements.txt` with the two top-level stable pins, then capture the exact resolved Python 3.12 environment in `requirements-lock.txt`:

```text
mlx==0.32.0
mlx-lm==0.31.3
```

- [ ] **Step 3: Add fixed quality prompts**

Store four JSONL records with stable IDs for factual accuracy, Python generation, exact-format instruction following and short-context retrieval.

- [ ] **Step 4: Document scope and stop conditions**

The runbook must use a repository-root `.venv`, a repository-local Hugging Face cache, batch size one, a 10 GiB MLX memory guideline and serial model processes. It must ban fine-tuning, `sudo`, `sysctl` changes, wired-memory changes and background servers.

- [ ] **Step 5: Verify documentation references**

Run:

```bash
rg -n "Qwen3.5|mlx_lm.benchmark|fine-tun|sysctl|\.venv" README.md experiments/mlx-qwen-tps
```

Expected: the model, official benchmark, deferral of fine-tuning and safety boundaries are all explicit.

### Task 2: Build the pure benchmark logic with TDD

**Files:**
- Create: `experiments/mlx-qwen-tps/benchlib.py`
- Create: `experiments/mlx-qwen-tps/tests/test_benchlib.py`

- [ ] **Step 1: Write failing parser and statistics tests**

Cover a released benchmark line such as:

```text
Trial 1:  prompt_tps=1234.500, generation_tps=88.250, peak_memory=2.750, total_time=2.100
```

Assert parsed floats, three-trial median and mean, sample standard deviation, min, max and percentage change. Reject missing fields and non-finite values.

- [ ] **Step 2: Run the tests and confirm the expected failure**

Run:

```bash
python3 -m unittest experiments/mlx-qwen-tps/tests/test_benchlib.py -v
```

Expected: import failure because `benchlib.py` does not exist.

- [ ] **Step 3: Implement the minimal parser and aggregation functions**

Expose:

```python
def parse_benchmark_trials(output: str) -> list[dict[str, float]]: ...
def summarize_trials(trials: list[dict[str, float]]) -> dict[str, dict[str, float]]: ...
def percent_change(baseline: float, candidate: float) -> float: ...
```

- [ ] **Step 4: Add failing safety parser tests**

Test `memory_pressure -Q` free percentages, `sysctl vm.swapusage` byte conversion and stop decisions for less than 10% free memory or more than 1 GiB swap growth.

- [ ] **Step 5: Implement safety parsing and decisions**

Expose `parse_free_percent`, `parse_swap_used_bytes` and `safety_stop_reason`. Return a specific reason or `None`.

- [ ] **Step 6: Run the pure unit tests**

Run:

```bash
python3 -m unittest discover -s experiments/mlx-qwen-tps/tests -v
```

Expected: all tests pass without MLX installed or a model download.

### Task 3: Add the supervised official benchmark runner

**Files:**
- Create: `experiments/mlx-qwen-tps/bench.py`
- Create: `experiments/mlx-qwen-tps/benchmark_worker.py`
- Modify: `experiments/mlx-qwen-tps/tests/test_benchlib.py`

- [ ] **Step 1: Write failing tests for commands and result records**

Test that the worker command includes the immutable local snapshot, `-p`, `-g`, `-b 1`, `-n 3`, `--delay 5`, and the 10 GiB memory argument. Test that JSON output contains schema version, model ID, revision, exact command, environment, all trials and summary statistics.

- [ ] **Step 2: Confirm the tests fail for missing command builders**

Run the discovery command and check that the new assertions fail for missing functions.

- [ ] **Step 3: Implement the CLI and child worker**

`bench.py preflight` must verify Darwin arm64, Python 3.12, repository-root `.venv`, at least 10 GiB disk free, memory free percentage and swap baseline. `bench.py run` must acquire an exclusive lock, resolve a local model snapshot, start one child, poll safety every 2 seconds, stop the child on a safety breach, parse the official output and write one JSON result without overwriting an existing file.

`benchmark_worker.py` must call:

```python
mx.set_memory_limit(memory_limit_bytes)
mlx_lm.benchmark.main()
```

It must not call `mx.set_wired_limit` or change any system setting.

- [ ] **Step 4: Run unit tests and CLI help**

Run:

```bash
python3 -m unittest discover -s experiments/mlx-qwen-tps/tests -v
python3 experiments/mlx-qwen-tps/bench.py --help
python3 experiments/mlx-qwen-tps/bench.py preflight
```

Expected: tests pass, help works, and preflight either passes in `.venv` or reports one actionable failed check before model loading.

### Task 4: Create and resolve the local Python environment

**Files:**
- Create: `experiments/mlx-qwen-tps/environment.txt`

- [ ] **Step 1: Create the repository-local environment**

Run:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r experiments/mlx-qwen-tps/requirements-lock.txt
```

- [ ] **Step 2: Record the resolved environment**

Capture Python, macOS, hardware, `mlx`, `mlx-lm` and every installed Python package version in `environment.txt`. Do not record serial numbers or hardware UUIDs.

- [ ] **Step 3: Verify package and model architecture compatibility**

Run:

```bash
.venv/bin/python -m mlx --version
.venv/bin/python -m mlx_lm --version
```

Expected: MLX 0.32.0 and MLX-LM 0.31.3.

### Task 5: Run the serial experiment and quality checks

**Files:**
- Create: `experiments/mlx-qwen-tps/results/2026-08-12-m3-pro.json`
- Create: `experiments/mlx-qwen-tps/results/quality-samples.json`

- [ ] **Step 1: Run the baseline**

Use `mlx-community/Qwen3.5-2B-MLX-4bit`, 2,048 prompt tokens, 128 generated tokens, batch one, one built-in warm-up and three measured trials.

- [ ] **Step 2: Run one-variable comparisons**

Run the same 2B model at 6-bit with all other controls unchanged. Run the same 4-bit baseline at 512 and 4,096 prompt tokens. Run Qwen3.5-0.8B 4-bit at the core 2,048/128 point as an explicitly labelled model-size trade-off, not a same-model optimisation.

- [ ] **Step 3: Run the fixed quality prompts outside timing**

Use normal EOS handling and the same decoding settings for each model. Save prompt, output and model revision. Score factual correctness, instruction compliance, formatting and repetition without treating the scores as a benchmark.

- [ ] **Step 4: Validate the result artifacts**

Run:

```bash
.venv/bin/python -m json.tool experiments/mlx-qwen-tps/results/2026-08-12-m3-pro.json
.venv/bin/python -m json.tool experiments/mlx-qwen-tps/results/quality-samples.json
```

Expected: both files are valid JSON and contain no absolute home paths or secrets.

### Task 6: Explain results, verify and create the PR

**Files:**
- Create: `experiments/mlx-qwen-tps/RESULTS.md`
- Modify: `experiments/mlx-qwen-tps/README.md`

- [ ] **Step 1: Write the evidence-led report**

Lead with the result. Cover motivation, hardware and software, hypothesis, method, safety checks, every trial, medians, variability, percentage changes, quality observations, limitations and what to test next. Keep prompt TPS, generation TPS, total time and peak memory distinct.

- [ ] **Step 2: Run the complete verification suite**

Run:

```bash
python3 -m unittest discover -s experiments/mlx-qwen-tps/tests -v
.venv/bin/python -m unittest discover -s experiments/mlx-qwen-tps/tests -v
git diff --check
```

- [ ] **Step 3: Request independent reviews**

Ask one Terra subagent to audit requirement coverage and another Terra subagent to review code quality and experiment validity. Fix every critical or important finding, then re-run verification.

- [ ] **Step 4: Commit and publish once**

Commit the final checked state, push `feat/mlx-qwen-tps` once, and open a PR whose body explains the experiment motivation, safety boundary, commands, measured result, learning, limitations and verification evidence.
