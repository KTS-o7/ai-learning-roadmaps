import time

import torch

N = 4096


def bench(dev, iters=20, dtype=torch.float32):
    a = torch.randn(N, N, device=dev, dtype=dtype)
    b = torch.randn(N, N, device=dev, dtype=dtype)
    for _ in range(5):  # warmup: cuBLAS init + autotune
        a @ b
    if dev == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            a @ b
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters  # ms
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    return (time.perf_counter() - t0) / iters * 1000  # ms


cpu_ms = bench("cpu")
gpu_ms = bench("cuda")
gpu_bf16_ms = bench("cuda", dtype=torch.bfloat16)
print(f"CPU fp32    {cpu_ms:8.2f} ms")
print(f"GPU fp32    {gpu_ms:7.2f} ms | speedup {cpu_ms / gpu_ms:6.1f}x")
print(f"GPU bf16    {gpu_bf16_ms:7.2f} ms | speedup {cpu_ms / gpu_bf16_ms:6.1f}x")
