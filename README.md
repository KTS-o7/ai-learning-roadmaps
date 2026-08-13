# AI Infra & MLOps Learning Roadmap

A 12-week, hands-on-first course for two software engineers learning AI infrastructure and MLOps from zero, using a single H100 GPU.

- **Baseline:** basic Python, no ML background
- **Pace:** 10–15 hrs/week per person (~3–4 months)
- **Setup:** one person has the H100 and runs experiments; the other curates materials, writes experiment runbooks, and reviews results
- **Philosophy:** run something first, *then* learn the theory to explain what you saw. Every week produces a working artifact and a written results log.

## How each week works

Each week lives in a folder (`week-01/`, `week-02/`, ...) containing:

| File | Owner | Contents |
|------|-------|----------|
| `README.md` | Curator | Goals, curated resources (watch/read *after* or *during* the lab, not before) |
| `EXPERIMENT.md` | Curator | The runbook: exact commands, what to observe, questions to answer |
| `RESULTS.md` | Runner | Logs, metrics, screenshots, surprises, answers to the questions |
| code/scripts | Both | The runnable experiment itself |

Weekly rhythm:

1. **Mon–Wed:** both do the lab prep — curator writes/refines `EXPERIMENT.md`, runner runs it on the H100, fills `RESULTS.md`
2. **Thu–Sat:** both consume the curated theory to explain what happened; curator designs follow-up variations
3. **Sun:** one sync call — review results, retro, lock next week

---

## Phase 1 — Foundations: GPUs and training (Weeks 1–3)

### Week 1 — Own the machine
- **Lab:** SSH into the box. Inventory it: `nvidia-smi`, driver/CUDA versions, VRAM, disk, network. Install a sane dev environment (Miniconda/uv, PyTorch with CUDA). Run the PyTorch "is CUDA available" smoke test. Benchmark: time a matrix multiply on CPU vs GPU.
- **Learn after:** what a GPU is (SIMT, SMs, HBM), CUDA vs PyTorch relationship.
- **Resources:** PyTorch 60-min blitz (skim), Karpathy *Zero to Hero* lecture 1.

### Week 2 — Train something end to end
- **Lab:** Train a small MLP on MNIST *on the H100*, with a hand-written training loop (no Trainer abstractions). Log loss per step to a file. Then break it on purpose: run out of VRAM by scaling batch size; observe `nvidia-smi` while training.
- **Learn after:** forward/backward pass, autograd, why GPUs like big batches, VRAM anatomy.
- **Resources:** Karpathy lectures 2–3, PyTorch autograd docs.

### Week 3 — A real model, measured
- **Lab:** Train a tiny GPT (nanoGPT-style, character-level) on a small corpus. Measure tokens/sec, VRAM usage, loss curves. Experiment: double the model size — what breaks first?
- **Learn after:** transformers at a high level, parameter counting, FLOPs intuition, GPU utilization.
- **Resources:** Karpathy "Let's build GPT" lecture, nanoGPT repo.

**Phase 1 exit check:** you can train a small transformer on the H100 from a script you understand line by line, and explain where the time and memory go.

---

## Phase 2 — Training & experiment ops (Weeks 4–7)

### Week 4 — Fine-tune a real LLM
- **Lab:** Fine-tune a small open model (e.g. Qwen/Llama 1–3B class) on an instruction dataset with Hugging Face `Trainer`. Full fine-tune vs LoRA — compare VRAM and time. Push the adapter to the Hub (or local artifact store).
- **Learn after:** transfer learning, PEFT/LoRA math intuition, the Hugging Face ecosystem.
- **Resources:** HF PEFT docs, HF LLM course (fine-tuning chapter).

### Week 5 — Stop losing track of experiments
- **Lab:** Rerun Week 4's fine-tune three times with different hyperparameters, tracking everything in Weights & Biases (or MLflow, self-hosted on the box). Compare runs in the dashboard. Then version the dataset with DVC.
- **Learn after:** experiment tracking, artifact management, data versioning, reproducibility (seeds, env capture).
- **Resources:** W&B quickstart, DVC get-started, *Made With ML* tracking lesson.

### Week 6 — Profile and optimize
- **Lab:** Take the Week 3 nanoGPT training and make it faster: PyTorch Profiler + `nsys`-style timeline reading, then apply mixed precision (bf16 — this is why you have an H100), gradient checkpointing, `torch.compile`, FlashAttention. Quantify each change: tokens/sec and VRAM before/after.
- **Learn after:** the GPU memory hierarchy, compute vs memory-bound kernels, why bf16 exists, what FlashAttention actually does.
- **Resources:** PyTorch Profiler docs, Horace He's "Making Deep Learning Go Brrrr", FlashAttention paper (skim).

### Week 7 — Reproducible environments & CI for ML
- **Lab:** Containerize the Week 4 fine-tune with Docker (NVIDIA Container Toolkit). Make `docker run` reproduce the whole experiment. Add a tiny CI check (lint + smoke train on CPU in GitHub Actions) and a `Makefile`/task runner for common commands.
- **Learn after:** containers for GPU workloads, dependency pinning, why ML reproducibility is harder than normal software.
- **Resources:** NVIDIA Container Toolkit docs, MLOps Zoomcamp (deployment/env sections).

**Phase 2 exit check:** a fine-tuning experiment that is tracked, versioned, containerized, and reproducible by a stranger from the repo alone.

---

## Phase 3 — Production & systems (Weeks 8–12)

### Week 8 — Serve the model
- **Lab:** Serve the Week 4 model behind an HTTP API: first naive (HF `generate` in FastAPI), then with vLLM. Benchmark both: latency, throughput (req/s), VRAM. Load-test with a simple script.
- **Learn after:** inference vs training workloads, KV cache, why vLLM is fast (paged attention, continuous batching).
- **Resources:** vLLM docs/quickstart, vLLM paper (skim §1–3).

### Week 9 — Squeeze inference
- **Lab:** Quantize the served model (AWQ/GPTQ or FP8 on H100) and re-benchmark: quality (eval on a small task set) vs latency/VRAM. Try speculative decoding or prefix caching if time allows.
- **Learn after:** quantization schemes, the quality/speed trade-off, inference-time optimizations landscape.
- **Resources:** vLLM quantization docs, a GPTQ/AWQ explainer.

### Week 10 — Distributed training, honestly
- **Lab:** One GPU, but learn the real thing: implement data parallelism manually (split batches, all-reduce gradients with `torch.distributed` across 2 processes on the same GPU), then use FSDP/DeepSpeed ZeRO to shard a model that's too big to fit. Understand what *would* change with 8 GPUs (NVLink, NCCL).
- **Learn after:** DDP vs FSDP vs tensor/pipeline parallelism, communication overhead, ZeRO stages.
- **Resources:** PyTorch distributed tutorials, ZeRO paper (skim), Hugging Face parallelism guide (excellent single reference).

### Week 11 — Operate it
- **Lab:** Add ops around the Week 8 service: structured logging, Prometheus metrics + Grafana dashboard (GPU utilization, req latency, error rate), a model registry entry, and a simple rollback path. Simulate drift: serve a stale model and detect the quality drop with an eval script.
- **Learn after:** observability for ML services, monitoring vs traditional SRE, drift detection basics.
- **Resources:** MLOps Zoomcamp monitoring module, Prometheus/Grafana quickstarts.

### Week 12 — Capstone
- **Lab:** One project that uses everything: pick a small task, fine-tune a model for it (tracked, versioned, containerized), serve it with vLLM (quantized, benchmarked), put monitoring around it, and write a one-page "system card" documenting the whole lifecycle. Both of you present it on the final sync call.
- **Learn after:** whatever the capstone exposed as a gap. This is the review week.

---

## Ongoing habits (all 12 weeks)

- Keep a shared `journal.md` — one entry per sync call: what worked, what broke, what to dig into.
- Every experiment must answer its `EXPERIMENT.md` questions in `RESULTS.md` — unanswered questions roll into the next week.
- Break things deliberately at least once a week. On a single H100 with no prod users, breaking is free learning.

## Master resource list (the curated canon)

- **Karpathy — Neural Networks: Zero to Hero** (weeks 1–3)
- **PyTorch official tutorials** (throughout)
- **Hugging Face LLM Course + PEFT/distributed docs** (weeks 4, 8–10)
- **Made With ML** (weeks 5, 7 — MLOps discipline)
- **MLOps Zoomcamp (DataTalksClub)** (weeks 7, 11)
- **vLLM docs + paper** (weeks 8–9)
- **Horace He — Making Deep Learning Go Brrrr** (week 6)
- **Papers to skim, not study:** FlashAttention, ZeRO, vLLM/PagedAttention

## Possible extensions (post-week 12)

- Multi-node: borrow/rent a second GPU box, redo Week 10 for real
- Ray for distributed data processing and training orchestration
- Kubernetes + KServe/Seldon for real production serving
- RLHF/DPO fine-tuning
- CUDA/Triton kernel writing

## Side experiments

- [MLX Qwen throughput on Apple Silicon](experiments/mlx-qwen-tps/README.md) — measure prompt and generation throughput safely on an 18 GB M3 Pro before attempting fine-tuning

This lab is separate from the H100 sequence. It does not replace the MNIST training work planned for Week 2.
