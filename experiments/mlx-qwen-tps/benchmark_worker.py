"""Apply a conservative MLX memory guideline, then run the released benchmark."""

from __future__ import annotations

import argparse
import sys


GIB = 1024**3
MAX_MEMORY_LIMIT_GIB = 10


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--memory-limit-gib", type=int, required=True)
    safety_args, benchmark_args = parser.parse_known_args()
    if not 1 <= safety_args.memory_limit_gib <= MAX_MEMORY_LIMIT_GIB:
        raise SystemExit(
            f"memory limit must be between 1 and {MAX_MEMORY_LIMIT_GIB} GiB"
        )

    import mlx.core as mx
    from mlx_lm.benchmark import main as benchmark_main

    memory_limit_bytes = safety_args.memory_limit_gib * GIB
    mx.set_memory_limit(memory_limit_bytes)
    print(f"Safety: MLX memory guideline={safety_args.memory_limit_gib} GiB")

    sys.argv = [sys.argv[0], *benchmark_args]
    benchmark_main()


if __name__ == "__main__":
    main()
