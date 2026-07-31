# Roadmap notes — corrections from research (2026-07)

These amend `README.md` (which is currently write-locked on this machine — see notes to user).

- **Week 3:** nanoGPT is archived upstream (Nov 2025). Its successor is [nanochat](https://github.com/karpathy/nanochat). Either works for the tiny-GPT lab; decide when you get there.
- **Weeks 1–7, any PyTorch install:** current stable is PyTorch 2.12 with CUDA 13.x wheels (CUDA 12.8 deprecated; 12.6 = legacy fallback). Ignore tutorials saying `cu121`/`cu128`. Driver floor: ≥ 580 for cu13 wheels, ≥ 525 for cu126.
- **Week 6 correction:** bf16 tensor cores started with **Ampere (A100)**, not Hopper. What's new on H100/Hopper is FP8 (Transformer Engine) and 4th-gen tensor cores (~3× A100 bf16 throughput).
- **PyTorch Blitz URL:** canonical domain is now `docs.pytorch.org` (old `pytorch.org/tutorials` links redirect).
