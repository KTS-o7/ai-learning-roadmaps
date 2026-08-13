#!/usr/bin/env python3
"""Guard the serial MLX structured-output worker and create immutable evidence."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from bench import (
    EXPECTED_VENV,
    EXPERIMENT_DIR,
    MAX_RUN_SECONDS,
    collect_environment,
    exclusive_benchmark_lock,
    redact_local_paths,
    require_preflight,
    resolve_snapshot,
    safe_output_path,
    supervise,
    validate_model_selection,
)
from benchlib import validate_revision, write_json_exclusive
from tool_eval_lib import load_cases, parse_tool_eval_payload, sha256_file, validate_case_bundle


MODEL_ID = "mlx-community/Qwen3.5-2B-MLX-4bit"
MODEL_REVISION = "93760be4f1f69842a46bc13dbdc0f19e291392a3"
MAX_CASES = 120
MAX_TOKENS = 256
MAX_RETRIES = 1
MEMORY_LIMIT_GIB = 10
CASES_PATH = EXPERIMENT_DIR / "tool_eval_cases.jsonl"
FILLERS_PATH = EXPERIMENT_DIR / "tool_eval_fillers.json"
WORKER_PATH = EXPERIMENT_DIR / "tool_eval_worker.py"
SOURCE_PATHS = (
    EXPERIMENT_DIR / "tool_eval.py",
    EXPERIMENT_DIR / "tool_eval_worker.py",
    EXPERIMENT_DIR / "tool_eval_lib.py",
    EXPERIMENT_DIR / "bench.py",
    EXPERIMENT_DIR / "benchlib.py",
    CASES_PATH,
    FILLERS_PATH,
    EXPERIMENT_DIR / "requirements-lock.txt",
)


def evaluator_commit() -> str:
    """Bind the measured output to the checkout that ran it."""
    output = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=EXPERIMENT_DIR.parents[1], check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    if len(output) != 40:
        raise RuntimeError("could not resolve a full evaluator commit")
    return output


def source_hashes() -> dict[str, str]:
    return {path.name: sha256_file(path) for path in SOURCE_PATHS}


def _finite_json(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if type(value) in (int, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_finite_json(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _finite_json(item) for key, item in value.items())
    return False


def validate_worker_payload(
    payload: dict[str, Any], *, cases: list[dict[str, Any]], case_hash: str,
    filler_hash: str, commit: str, expected_source_hashes: dict[str, str],
) -> None:
    """Reject incomplete, mutable or numerically unsafe child evidence."""
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("worker payload requires schema_version 1")
    if not _finite_json(payload):
        raise ValueError("worker payload must contain finite JSON values")
    settings = payload.get("settings")
    expected_settings = {
        "max_cases": MAX_CASES, "max_tokens": MAX_TOKENS,
        "max_retries": MAX_RETRIES, "memory_limit_gib": MEMORY_LIMIT_GIB,
        "batch_size": 1, "sampling": "greedy", "warmup_runs": 1,
    }
    if settings != expected_settings:
        raise ValueError("worker payload settings do not match the fixed protocol")
    if payload.get("case_bundle_sha256") != case_hash or payload.get("filler_bundle_sha256") != filler_hash:
        raise ValueError("worker payload source hashes do not match frozen inputs")
    if payload.get("evaluator_commit") != commit:
        raise ValueError("worker payload evaluator commit does not match parent")
    child_sources = payload.get("source_hashes")
    for name in ("tool_eval_worker.py", "tool_eval_lib.py"):
        if not isinstance(child_sources, dict) or child_sources.get(name) != expected_source_hashes[name]:
            raise ValueError(f"worker payload source hash mismatch for {name}")
    output_cases = payload.get("cases")
    if not isinstance(output_cases, list) or len(output_cases) != MAX_CASES:
        raise ValueError("worker payload must contain exactly 120 cases")
    expected_ids = [case["id"] for case in cases]
    actual_ids = [case.get("id") if isinstance(case, dict) else None for case in output_cases]
    if actual_ids != expected_ids:
        raise ValueError("worker payload case IDs do not match the frozen bundle")
    for result, case in zip(output_cases, cases, strict=True):
        if result.get("track") != case["track"] or result.get("target_tokens") != case["target_tokens"]:
            raise ValueError("worker payload case metadata does not match frozen bundle")
        if not isinstance(result.get("raw_score"), dict) or not isinstance(result.get("guarded_score"), dict):
            raise ValueError("worker payload case scores are missing")
        if type(result["raw_score"].get("strict_pass")) is not bool or type(result["guarded_score"].get("strict_pass")) is not bool:
            raise ValueError("worker payload strict scores must be booleans")
        if result.get("retry_count") not in (0, 1):
            raise ValueError("worker payload allows at most one retry")


def safe_raw_output_path(raw_output: str) -> Path:
    path = safe_output_path(raw_output)
    raw_root = (EXPERIMENT_DIR / "results" / "raw").resolve()
    if raw_root not in path.parents:
        raise ValueError("tool evaluation raw output must be under results/raw")
    return path


def public_command(label: str, output_path: Path) -> list[str]:
    return [
        ".venv/bin/python", "experiments/mlx-qwen-tps/tool_eval.py", "run",
        "--label", label, "--model", MODEL_ID, "--revision", MODEL_REVISION,
        "--max-seconds", f"{MAX_RUN_SECONDS:g}", "--output",
        str(output_path.relative_to(EXPERIMENT_DIR.parents[1])),
    ]


def run(args: argparse.Namespace) -> None:
    if args.model != MODEL_ID or args.revision != MODEL_REVISION:
        raise ValueError("tool evaluation is pinned to the reviewed Qwen3.5-2B 4-bit snapshot")
    if args.max_seconds != MAX_RUN_SECONDS:
        raise ValueError("tool evaluation requires the fixed 600-second safety cap")
    validate_revision(args.revision)
    validate_model_selection(args.model, args.revision)
    if not args.label or not args.label.replace("-", "").isalnum() or args.label.lower() != args.label:
        raise ValueError("label must contain lowercase letters, numbers and hyphens")
    output_path = safe_raw_output_path(args.output)
    cases = load_cases(CASES_PATH)
    validate_case_bundle(cases, expected_count=MAX_CASES)
    case_hash, filler_hash = sha256_file(CASES_PATH), sha256_file(FILLERS_PATH)
    commit = evaluator_commit()
    hashes = source_hashes()
    initial = require_preflight()
    with exclusive_benchmark_lock():
        snapshot, resolved_revision = resolve_snapshot(args.model, args.revision, allow_download=args.allow_download)
        command = [
            str(EXPECTED_VENV / "bin" / "python"), str(WORKER_PATH),
            "--model", str(snapshot), "--cases", str(CASES_PATH), "--fillers", str(FILLERS_PATH),
            "--case-hash", case_hash, "--filler-hash", filler_hash,
            "--evaluator-commit", commit, "--memory-limit-gib", str(MEMORY_LIMIT_GIB),
            "--max-tokens", str(MAX_TOKENS), "--max-retries", str(MAX_RETRIES),
        ]
        print(f"Running {args.label}: one warm-up and {MAX_CASES} serial evaluation cases")
        worker_output, safety = supervise(
            command, initial["swap_used_bytes"], max_seconds=MAX_RUN_SECONDS,
            capture_host_metrics=True,
        )
    payload = parse_tool_eval_payload(worker_output)
    validate_worker_payload(payload, cases=cases, case_hash=case_hash, filler_hash=filler_hash, commit=commit, expected_source_hashes=hashes)
    payload.update({
        "label": args.label,
        "model": {"id": args.model, "revision": resolved_revision},
        "command": public_command(args.label, output_path),
        "environment": collect_environment(),
        "safety": safety,
        "source_hashes": hashes,
        "worker_log": redact_local_paths("\n".join(line for line in worker_output.splitlines() if not line.startswith("TOOL_EVAL_JSON="))),
    })
    write_json_exclusive(output_path, payload)
    print(f"Saved {output_path.relative_to(EXPERIMENT_DIR.parents[1])}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the guarded 120-case MLX tool-calling evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="check host readiness without loading MLX")
    run_parser = sub.add_parser("run", help="run the one fixed serial evaluation")
    run_parser.add_argument("--label", required=True)
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--model", default=MODEL_ID)
    run_parser.add_argument("--revision", default=MODEL_REVISION)
    run_parser.add_argument("--max-seconds", type=float, default=MAX_RUN_SECONDS)
    run_parser.add_argument("--allow-download", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            initial = require_preflight()
            print(json.dumps({"ok": True, "snapshot": initial}, indent=2, sort_keys=True))
        else:
            run(args)
    except (FileExistsError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
