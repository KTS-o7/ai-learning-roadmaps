# Week 1 — Experiment Runbook

**Runner:** execute every step on the H100 box. Paste real output (trimmed) into `RESULTS.md` as you go. Answer the questions at the end — don't skip them; they're the point.

> Note: commands verified against PyTorch 2.12 / CUDA 13 (mid-2026). Older tutorials saying `cu121`/`cu128` are stale — CUDA 12.8 was deprecated in PyTorch 2.12.

## Part 0 — Baseline inventory (15 min)

```bash
uname -a && lsb_release -a 2>/dev/null
lscpu | grep -E 'Model name|^CPU\(s\)'
free -h
df -h /
```

Record: OS, CPU model/core count, RAM, free disk.

## Part 1 — GPU inventory (20 min)

```bash
nvidia-smi
```

Then the scripted version — save this output verbatim into `RESULTS.md`:

```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,power.limit --format=csv
```

MIG check (MIG = partitioning one GPU into isolated slices; you want it OFF for full-GPU training):

```bash
nvidia-smi --query-gpu=mig.mode.current --format=csv
```

Questions to answer in `RESULTS.md`:

- Exact GPU model (H100 SXM5? PCIe? NVL — check power limit: 700W ≈ SXM, 350W ≈ PCIe, 400W ≈ NVL) and total VRAM.
- Driver version, and the max CUDA version it supports (top-right of `nvidia-smi`). This decides your wheel: CUDA 13.x wheels need driver ≥ 580, CUDA 12.6 wheels need ≥ 525.
- Is MIG enabled?

## Part 2 — Python environment with uv (30 min)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # or restart shell

mkdir -p ~/ai-course/week-01 && cd ~/ai-course/week-01
uv venv --python 3.12 .venv
source .venv/bin/activate

# auto-detects the driver and picks the right CUDA wheel:
uv pip install torch --torch-backend=auto
```

(If `--torch-backend=auto` misbehaves, fall back: `uv pip install torch --index-url https://download.pytorch.org/whl/cu126`)

Verify — this line must print `True` and the GPU name:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Also check `nvcc --version` — expect "command not found". **That is fine**: pip wheels bundle the CUDA runtime; the toolkit is only needed for compiling custom CUDA code.

Record in `RESULTS.md`: torch version, bundled CUDA version, GPU name.

## Part 3 — CPU vs GPU benchmark (30 min)

Create `bench.py` (also committed in this folder):

```python
import time
import torch

N = 4096

def bench(dev, iters=20):
    a = torch.randn(N, N, device=dev)
    b = torch.randn(N, N, device=dev)
    for _ in range(5):            # warmup: cuBLAS init + autotune
        a @ b
    if dev == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            a @ b
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters          # ms
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    return (time.perf_counter() - t0) / iters * 1000    # ms

cpu_ms = bench("cpu")
gpu_ms = bench("cuda")
print(f"CPU {cpu_ms:8.2f} ms | GPU {gpu_ms:7.2f} ms | speedup {cpu_ms/gpu_ms:6.1f}x")
```

Run it. Then run these variations and record the numbers:

1. `N = 512` — is the GPU still faster? Why/why not?
2. Add `dtype=torch.bfloat16` to the `torch.randn` calls (GPU only) — what happens to GPU time?
3. While the benchmark runs, in a second terminal: `nvidia-smi dmon -s pucm -d 1` — record peak power draw and memory used.

Optional: `uvx nvitop` — an htop for the GPU. Play with it while the benchmark runs.

## Part 4 — Break it on purpose (15 min)

```python
# oom.py
import torch
x = torch.randn(50000, 50000, device="cuda")   # ~10 GB in fp32... keep doubling
y = torch.randn(100000, 100000, device="cuda") # ~40 GB
z = torch.randn(200000, 200000, device="cuda") # ~160 GB -> boom
```

Record the exact error message. Note how much VRAM was actually free (`nvidia-smi`) vs what the tensors needed. Compute the fp32 byte cost of a 200k×200k matrix by hand and check your math against the error.

## Questions for RESULTS.md

1. Why does a 512×512 matmul not show the same GPU speedup as 4096×4096?
2. CUDA kernels are asynchronous — what does that mean, and why does timing without `synchronize()` lie?
3. Why is warmup needed before timing?
4. bf16 halves the bytes vs fp32. Did the benchmark get ~2× faster? Why might it be more or less than 2×?
5. The OOM error mentioned an allocation in bytes. Does it match your hand calculation (elements × 4 bytes for fp32)?
