# AI Course — Week 01 GPU Benchmark Results

## 1. System Configuration

### GPU

| Property | Result |
|---|---|
| GPU | Tesla V100-PCIE-16GB |
| GPU Memory | 16,384 MiB (16 GB) |
| NVIDIA Driver | 580.173.02 |
| CUDA Version reported by `nvidia-smi` | 13.0 |
| GPU Bus ID | 00000000:37:00.0 |
| GPU Utilization at idle | 0% |
| GPU Temperature at idle | 57°C |
| Power Draw at idle | 31.10 W |
| Power Limit | 250 W |
| MIG | N/A |
| ECC | 0 volatile uncorrectable errors |
| Persistence Mode | Off |

### Host

| Property | Result |
|---|---|
| Host | k8s-worker02-noble |
| OS | Ubuntu 22.04.5 LTS (Jammy) |
| Kernel | 5.15.0-186-generic |
| CPU | Intel Xeon Silver 4116 @ 2.10 GHz |
| CPU Cores/Threads reported | 48 |
| System RAM | 251 GiB |
| Swap | 0 |
| Root filesystem | 98 GiB |
| Root filesystem usage | 34 GiB used / 60 GiB available |

---

## 2. Initial GPU Health Check

Command:

```bash
nvidia-smi
```

Result:

- GPU detected correctly as **Tesla V100-PCIE-16GB**
- Driver version: **580.173.02**
- CUDA version reported by `nvidia-smi`: **13.0**
- GPU memory: **0 MiB / 16384 MiB**
- GPU utilization: **0%**
- Power: **31 W / 250 W**
- Temperature: **57°C**
- No running GPU processes

This confirms that the GPU is visible to the NVIDIA driver and is idle before running workloads.

---

## 3. PyTorch / CUDA Check

Command used:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Result:

```text
2.13.0+cu132 13.2 True Tesla V100-PCIE-16GB
```

PyTorch was able to detect the GPU and reported:

- PyTorch: `2.13.0+cu132`
- PyTorch CUDA build: `13.2`
- `torch.cuda.is_available()`: `True`
- GPU: `Tesla V100-PCIE-16GB`

### Compatibility warning

PyTorch also reported:

```text
Found GPU0 Tesla V100-PCIE-16GB which is of compute capability (CC) 7.0.

Your installed torch==2.13.0+cu132 does not include kernels for this GPU.
```

The installed PyTorch build listed support beginning at compute capability 7.5.

Therefore, although CUDA device detection succeeded, the installed PyTorch build reported that it does not contain kernels for the V100's compute capability 7.0.

This should be considered when interpreting benchmark results and when selecting a PyTorch/CUDA build for further experiments.

---

## 4. NumPy Warning

The PyTorch test also produced:

```text
UserWarning: Failed to initialize NumPy: No module named 'numpy'
```

This is a separate Python dependency issue and is not a GPU detection failure.

Recommended fix:

```bash
uv pip install numpy
```

---

## 5. Matrix Multiplication Benchmark

The benchmark used PyTorch matrix multiplication:

```python
a @ b
```

The benchmark included:

- 5 warmup iterations
- CUDA synchronization before timing
- CUDA events for GPU timing
- Multiple iterations for averaging

This is appropriate because CUDA kernel launches are asynchronous and the first operations may include initialization overhead.

### Benchmark result — 4096 × 4096

```text
CPU   186.18 ms | GPU   11.08 ms | speedup   16.8x
```

Calculated speedup:

```text
186.18 / 11.08 ≈ 16.8x
```

### Benchmark result — smaller matrix

A smaller benchmark produced:

```text
CPU     0.41 ms | GPU    0.04 ms | speedup   11.0x
```

The smaller workload produced a lower speedup.

This is expected because matrix multiplication scales approximately as `O(N^3)`. Larger matrices provide substantially more parallel work for the GPU and amortize fixed GPU launch/runtime overhead more effectively.

For example:

```text
(4096 / 1024)^3 = 64
```

So a 4096 × 4096 matrix multiplication has approximately 64× the computational work of a 1024 × 1024 multiplication.

---

## 6. CUDA Timing Observation

CUDA operations are asynchronous from the CPU's perspective.

Without synchronization, code such as:

```python
start = time.perf_counter()
a @ b
end = time.perf_counter()
```

can measure primarily the time required to launch the GPU operation rather than the time required for the GPU to finish the computation.

The benchmark therefore uses:

```python
torch.cuda.synchronize()
```

before/after the measured GPU section.

CUDA events are also used:

```python
start.record()
...
end.record()
torch.cuda.synchronize()
```

This provides a more accurate measurement of GPU execution time.

---

## 7. Warmup Observation

The benchmark performs:

```python
for _ in range(5):
    a @ b
```

before timing.

Warmup helps avoid including one-time initialization effects such as CUDA/cuBLAS initialization and other startup overhead in the measured steady-state performance.

Therefore, the reported 11.08 ms GPU time is intended to represent repeated execution rather than first-use initialization.

---

## 8. BF16 Experiment

The experiment requested changing GPU tensor creation from FP32 to BF16:

```python
torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
```

### Expected memory difference

FP32:

```text
4 bytes / element
```

BF16:

```text
2 bytes / element
```

Therefore, BF16 requires approximately half the storage of FP32 for the same number of elements.

However, no BF16 benchmark timing result was included in the pasted output, so a BF16 speedup cannot be calculated from the available results.

Also, the Tesla V100 is an older Volta-generation GPU. It does not provide the native BF16 Tensor Core acceleration available on newer architectures such as Ampere and Hopper. Therefore, a 2× BF16 speedup should not be assumed for this V100.

---

## 9. GPU Monitoring

Baseline `nvidia-smi` measurements:

```text
GPU utilization: 0%
Memory used:     0 MiB
Temperature:     57°C
Power draw:      31.10 W
Power limit:     250 W
```

At the time of the baseline measurement:

```text
No running processes found
```

This establishes that the GPU was idle before the benchmark.

The requested monitoring command was:

```bash
nvidia-smi dmon -s pucm -d 1
```

This can be used in a second terminal while the benchmark runs to observe GPU activity, power, utilization, and memory-related metrics.

No peak workload power/memory values were included in the pasted results, so those values are not recorded here.

---

## 10. GPU Out-Of-Memory Experiment

The OOM test attempted:

```python
y = torch.randn(100000, 100000, device="cuda")
```

### Hand calculation

Number of elements:

```text
100,000 × 100,000
= 10,000,000,000 elements
```

`torch.randn()` defaults to FP32, which uses 4 bytes per element:

```text
10,000,000,000 × 4
= 40,000,000,000 bytes
```

This is approximately:

```text
37.25 GiB
```

### Actual PyTorch error

PyTorch reported:

```text
memory allocation failed with OOM
while trying to allocate 40001077248 bytes
```

and:

```text
Tried to allocate 37.25 GiB
```

The calculated value and reported value therefore match closely.

### Why it failed

At the time of the OOM:

```text
GPU total capacity: 15.77 GiB
GPU free:            6.14 GiB
```

The requested allocation was:

```text
37.25 GiB
```

Therefore:

```text
37.25 GiB requested
>
15.77 GiB total GPU capacity
```

and the allocation could not succeed.

PyTorch also reported:

```text
9.62 GiB memory in use by this process/non-PyTorch usage
9.31 GiB allocated by PyTorch
```

The key conclusion is that the tensor itself requires substantially more memory than the V100 provides.

---

## 11. Overall Findings

### GPU

The NVIDIA V100 is correctly detected by the host:

```text
Tesla V100-PCIE-16GB
16 GiB VRAM
250 W power limit
```

The GPU is idle at baseline with:

```text
0% utilization
0 MiB memory usage
31.10 W power draw
```

### PyTorch

PyTorch successfully detects CUDA:

```text
torch.cuda.is_available() = True
```

However, the installed `torch==2.13.0+cu132` build reported that it does not include kernels for the V100's compute capability 7.0. A compatible PyTorch build should therefore be used for reliable V100 workloads.

### Performance

The 4096 × 4096 matrix multiplication achieved:

```text
16.8× GPU speedup
```

compared with CPU execution.

The smaller benchmark achieved:

```text
11.0× GPU speedup
```

showing that GPU acceleration becomes more advantageous as the workload grows.

### Memory

The OOM experiment demonstrated that a:

```text
100000 × 100000 FP32 tensor
```

requires approximately:

```text
37.25 GiB
```

which exceeds the V100's approximately 16 GiB capacity.

### Main lessons

1. Larger, highly parallel workloads generally allow the GPU to show greater performance advantages.
2. CUDA timing must account for asynchronous execution using synchronization or CUDA events.
3. Warmup removes first-use initialization effects from benchmark measurements.
4. BF16 uses half the storage of FP32, but reduced storage does not automatically mean 2× faster execution.
5. GPU VRAM is a hard resource limit; tensor size must fit within available GPU memory.
6. GPU architecture and PyTorch build compatibility matter when selecting CUDA/PyTorch versions.
