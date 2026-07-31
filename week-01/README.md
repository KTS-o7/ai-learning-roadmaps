# Week 1 — Own the machine

**Goal:** get full command of the H100 box — know its hardware, set up a reproducible Python/PyTorch environment, and prove the GPU works with a benchmark you can explain.

## This week's lab

See `EXPERIMENT.md` (the runbook). Runner executes it, records everything in `RESULTS.md`.

## Learn after the lab (~4 hrs)

Watch/read these *after* running the experiment — they'll explain what you saw.

| Resource | Link | Why | Time |
|---|---|---|---|
| Karpathy — Zero to Hero, Lecture 1: "building micrograd" | https://www.youtube.com/watch?v=VMj-3S1tku0 | Backprop/autograd built from scratch in pure Python. The foundation for everything. Notebooks: https://github.com/karpathy/nn-zero-to-hero | ~2.5h |
| Mark Harris — "An Even Easier Introduction to CUDA" | https://developer.nvidia.com/blog/even-easier-introduction-cuda/ | SMs, threads/blocks, why memory bandwidth is the whole game | 30 min |
| Stephen Jones — "How CUDA Programming Works" (GTC talk) | Slides PDF (free): https://indico.cern.ch/event/1517239/attachments/3021423/5401225/GTC%20Fall%202022%20-%20A41101%20-%20How%20CUDA%20Programming%20-%20Works%20-%20ATLAS%20TRAINING.pdf (video is registration-gated at nvidia.com/on-demand) | Best visual explanation of SIMT, warps, occupancy | 40 min |
| Lam Research — "High Bandwidth Memory (HBM) Explained" | https://newsroom.lamresearch.com/high-bandwidth-memory-explained-semi-101 | Why your H100's 80 GB of HBM3 matters more than its FLOPs | 15 min |
| PyTorch 60-Minute Blitz (Part 1: Tensors only) | https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html | Just the tensors section this week | 20 min |

## Exit check

You can answer, without looking anything up:

1. What GPU is in the box, how much VRAM, SXM or PCIe, MIG on or off?
2. What driver version, and which CUDA wheel variants can it run?
3. Why did the GPU benchmark need warmup and `torch.cuda.synchronize()`?
4. Roughly how much faster is the H100 than CPU at a 4096×4096 matmul, and why?
