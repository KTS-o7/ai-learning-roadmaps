"""Generate fixed, untimed quality samples under the same MLX memory guideline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


GIB = 1024**3
MAX_MEMORY_LIMIT_GIB = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-limit-gib", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.memory_limit_gib <= MAX_MEMORY_LIMIT_GIB:
        raise SystemExit(
            f"memory limit must be between 1 and {MAX_MEMORY_LIMIT_GIB} GiB"
        )

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    from benchlib import load_quality_prompts

    mx.set_memory_limit(args.memory_limit_gib * GIB)
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)

    samples = []
    for prompt in load_quality_prompts(args.prompts):
        mx.random.seed(args.seed)
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        output = generate(
            model,
            tokenizer,
            prompt=rendered,
            max_tokens=args.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        samples.append(
            {
                "id": prompt["id"],
                "prompt": prompt["prompt"],
                "checks": prompt["checks"],
                "output": output,
            }
        )
        mx.clear_cache()

    payload = {
        "settings": {
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "thinking": False,
        },
        "samples": samples,
    }
    print("QUALITY_JSON=" + json.dumps(payload, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
