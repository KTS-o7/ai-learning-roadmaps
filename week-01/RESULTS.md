# Week 1 — Results

**Runner:** <!-- name -->
**Date(s):** <!-- when run -->

## Part 0 — Baseline

- OS:
- CPU:
- RAM:
- Free disk:

## Part 1 — GPU inventory

```
(paste nvidia-smi --query-gpu ... csv output here)
```

- GPU model + form factor (SXM/PCIe/NVL) and how you decided:
- VRAM total:
- Driver version / max CUDA supported:
- Wheel choice implied (cu13x or cu126):
- MIG enabled?

## Part 2 — Environment

- torch version / bundled CUDA / GPU name:
- Any setup hiccups and how you fixed them:

## Part 3 — Benchmark

| Variant | CPU ms | GPU ms | Speedup |
|---|---|---|---|
| N=4096 fp32 | | | |
| N=512 fp32 | | | |
| N=4096 bf16 (GPU only) | — | | — |

- Peak power draw / memory used during run (from `dmon`):

## Part 4 — OOM

- Exact error (first line + allocation size):
- Hand calculation of the failing tensor's bytes:

## Answers to runbook questions

1.
2.
3.
4.
5.

## Surprises / open questions (roll into next week)

-
