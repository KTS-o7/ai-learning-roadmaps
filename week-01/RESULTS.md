# Week 1 — CPU vs GPU Benchmark: Results & Notes

**Experimenter:** Prajwal Bhat
**Date / time of run:** Friday, August 21, 2026, approx. 05:56–06:10 (server local time)
**Machine:** Ubuntu 22.04.5 LTS, Intel Xeon Silver 4116 (48 vCPU), 251 GiB RAM, 1× Tesla V100-PCIE-16GB
**Hostname / host identifiers:** redacted for this writeup

---

## Part 0 — Baseline inventory

```
OS:            Ubuntu 22.04.5 LTS (kernel 5.15.0-186-generic)
CPU:           Intel(R) Xeon(R) Silver 4116 @ 2.10GHz, 48 CPUs
RAM:           251 GiB total, 212 GiB free
Disk (/):      98G total, 48G available
```

## Part 1 — GPU inventory

```
GPU:              Tesla V100-PCIE-16GB
Driver version:   580.173.02
Max CUDA (driver):13.0
VRAM:             16384 MiB
Power cap:        250W  -> this is a PCIe card, not SXM (SXM would be ~700W, NVL ~400W)
MIG:              off (single full GPU, not partitioned)
```

## Part 2 — Python environment

```
PyTorch:     2.13.0+cu126
CUDA build:  12.6
CUDA available: True
GPU detected: Tesla V100-PCIE-16GB
Compute capability: (7, 0)  -> Volta architecture
```

`nvcc --version` was not checked explicitly, but as expected, the pip torch wheel bundles its own CUDA runtime — a separate toolkit install isn't required just to run tensors on the GPU.

## Part 3 — CPU vs GPU benchmark

All numbers are the average of many iterations after a warmup pass, so they reflect steady‑state performance rather than one‑off timing noise.

### fp32 (default precision)

| Size | CPU | GPU | Speedup |
|---|---|---|---|
| 512×512 | 0.37–0.66 ms | 0.04 ms | ~10.5–17.9x |
| 4096×4096 | 155.80–167.73 ms | 10.82–10.84 ms | ~14.4–15.5x |

### bf16 (16‑bit "brain float")

| Size | CPU | GPU | Speedup |
|---|---|---|---|
| 512×512 | 1.79 ms | 0.07 ms | ~24.6x |
| 4096×4096 | 553.17–578.46 ms | 13.98–14.09 ms | ~39.3–41.4x |

### fp16 (16‑bit "half float")

The `--dtype fp16` run at size 4096 was kicked off but the output wasn't captured before this log ended — worth re-running and recording before submitting.

### Power / utilization while benchmarking (Part 3, step 3)

Not captured in this run — `nvidia-smi dmon` was not run alongside `bench.py`. Worth re-running with:
```
nvidia-smi dmon -s pucm -d 1
```
in a second terminal while `bench.py` runs, and logging the peak power draw and memory used.

## Part 4 — Break it on purpose (OOM)

```python
y = torch.randn(100000, 100000, device="cuda")  # attempted ~40 GB allocation
```

Actual error:
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 37.25 GiB.
GPU 0 has a total capacity of 15.77 GiB of which 6.14 GiB is free.
Including non-PyTorch memory, this process has 9.62 GiB memory in use.
```

Hand math check: a 100,000 × 100,000 fp32 tensor has 10,000,000,000 elements × 4 bytes/element = **40,000,000,000 bytes ≈ 37.25 GiB**. That matches the "Tried to allocate 37.25 GiB" line exactly (40,001,077,248 bytes reported by the allocator, essentially identical once you allow for rounding/allocator bookkeeping). The card only has 16 GiB total, so a 37+ GiB allocation was never going to fit regardless of how much was free.

---

## Answers to the assignment questions

**1. Why doesn't a 512×512 matmul show the same GPU speedup as 4096×4096?**

A matmul's cost scales roughly with N³, so a 4096×4096 multiply does about 512x more actual math than a 512×512 one — but it doesn't take 512x longer on the GPU, because the GPU has thousands of cores that need a large-enough workload to be kept busy. At 512×512, the work is small enough that fixed overhead (kernel launch, memory allocation, synchronization) makes up a big share of the total time, so the GPU is partly idle and doesn't show its full advantage. At 4096×4096, there's enough work to saturate the hardware, so the GPU's raw throughput advantage matters more and the speedup improves.

**2. CUDA kernels are asynchronous — what does that mean, and why does timing without `synchronize()` lie?**

When you launch a GPU operation, the CPU doesn't wait for it to finish — it hands the work off to the GPU's queue and immediately moves on to the next line of Python. This overlap is normally a performance feature. But it means that if you just wrap a `time.perf_counter()` around a loop of GPU calls, you're mostly timing how fast the CPU can *hand off* work, not how long the GPU actually took to *finish* it. `torch.cuda.synchronize()` forces the CPU to wait until all queued GPU work has actually completed, so the measured time reflects real GPU execution time.

**3. Why is warmup needed before timing?**

The first few GPU calls pay one-time setup costs that have nothing to do with steady-state performance — cuBLAS library initialization, kernel autotuning/algorithm selection for the given matrix shape, and memory allocator warmup. If you time the very first call, you're measuring these startup costs mixed in with the actual math. Running a few throwaway iterations first lets all of that settle, so the timed iterations measure the real, repeatable cost of the operation.

**4. bf16 halves the bytes vs fp32. Did the benchmark get ~2× faster? Why might it be more or less than 2×?**

No — in this run, bf16 was *slower* than fp32 on both CPU and GPU, not faster. The reason is that this V100 GPU is Volta (compute capability 7.0), and Volta's Tensor Cores were built specifically to accelerate **fp16**, not bf16 — bf16 Tensor Core support wasn't introduced until the Ampere generation (compute capability 8.0). With no dedicated bf16 hardware path, the GPU has to fall back to a slower, unaccelerated route. The CPU shows the same pattern for a similar reason: without native bf16 instruction support, PyTorch effectively emulates bf16 math, adding conversion overhead instead of saving anything. This is a useful reminder that "smaller dtype = faster" is only true when the hardware has a fast path built for that specific dtype — otherwise the reduced precision just adds overhead with no payoff. (fp16 is the one expected to actually show a speedup on this particular GPU, since Volta's Tensor Cores were designed for it — worth confirming once that run is redone and captured.)

**5. Does the OOM error's byte count match the hand calculation?**

Yes. 100,000 × 100,000 elements × 4 bytes (fp32) = 40,000,000,000 bytes ≈ 37.25 GiB, which matches both the "Tried to allocate 37.25 GiB" message and the raw byte count in the allocator warning (40,001,077,248 bytes).

---
