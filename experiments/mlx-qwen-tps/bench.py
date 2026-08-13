#!/usr/bin/env python3
"""Preflight and supervise the official MLX-LM efficiency benchmark."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from benchlib import (
    GIB,
    build_result_record,
    build_worker_command,
    parse_benchmark_trials,
    parse_free_percent,
    parse_process_snapshot,
    parse_quality_payload,
    parse_swap_used_bytes,
    parse_vm_stat,
    safety_stop_reason,
    validate_preflight,
    validate_revision,
    validate_trial_sequence,
    vm_stat_delta,
    write_json_exclusive,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
EXPECTED_VENV = REPO_ROOT / ".venv"
MODEL_CACHE = EXPERIMENT_DIR / ".cache" / "huggingface"
RESULTS_DIR = EXPERIMENT_DIR / "results"
LOCK_PATH = EXPERIMENT_DIR / ".benchmark.lock"
WORKER_PATH = EXPERIMENT_DIR / "benchmark_worker.py"
QUALITY_WORKER_PATH = EXPERIMENT_DIR / "quality_worker.py"
PROMPTS_PATH = EXPERIMENT_DIR / "prompts.jsonl"

EXPECTED_PACKAGES = {"mlx": "0.32.0", "mlx-lm": "0.31.3"}
ALLOWED_MODEL_REVISIONS = {
    "mlx-community/Qwen3.5-2B-MLX-4bit": (
        "93760be4f1f69842a46bc13dbdc0f19e291392a3"
    ),
    "mlx-community/Qwen3.5-2B-6bit": (
        "ba2bcf03dd5b502646de7e32b003cf538f2ca4d6"
    ),
    "mlx-community/Qwen3.5-0.8B-MLX-4bit": (
        "5d894f8cc4ef3e6c88537bf3746ed262f549da6a"
    ),
}
MAX_RUN_SECONDS = 600.0
# Safety probes gate the model child, so they must finish far sooner than the
# normal two-second supervisor cadence. One second leaves local macOS commands
# ample room while preventing a wedged probe from bypassing the 600-second cap.
SAFETY_PROBE_TIMEOUT_SECONDS = 1.0
OPTIONAL_TELEMETRY_TIMEOUT_SECONDS = 0.5
LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
PRIVATE_TELEMETRY_PATH = re.compile(r"/(?:Users|private|var|tmp)(?:/[^\s'\"]*)*")
TELEMETRY_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
TELEMETRY_SERIAL = re.compile(r"(?im)^(.*\bserial(?: number)?\s*[:=]\s*)\S+.*$")


def checked_output(command: list[str], *, timeout: float | None = None) -> str:
    arguments: dict[str, Any] = {
        "check": True,
        "capture_output": True,
        "text": True,
    }
    if timeout is not None:
        arguments["timeout"] = timeout
    return subprocess.run(command, **arguments).stdout.strip()


def safety_snapshot() -> tuple[float, float]:
    free_percent = parse_free_percent(
        checked_output(
            ["memory_pressure", "-Q"], timeout=SAFETY_PROBE_TIMEOUT_SECONDS
        )
    )
    swap_used_bytes = parse_swap_used_bytes(
        checked_output(
            ["sysctl", "vm.swapusage"], timeout=SAFETY_PROBE_TIMEOUT_SECONDS
        )
    )
    return free_percent, swap_used_bytes


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in EXPECTED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def collect_environment() -> dict[str, str]:
    versions = package_versions()
    return {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "hardware_model": checked_output(["sysctl", "-n", "hw.model"]),
        "memory_bytes": checked_output(["sysctl", "-n", "hw.memsize"]),
        "cpu_cores": checked_output(["sysctl", "-n", "hw.ncpu"]),
        "power_source": checked_output(["pmset", "-g", "batt"]).splitlines()[0],
        "mlx": versions["mlx"],
        "mlx_lm": versions["mlx-lm"],
    }


def preflight_failures() -> tuple[list[str], dict[str, float]]:
    free_percent, swap_used_bytes = safety_snapshot()
    failures = validate_preflight(
        system=platform.system(),
        machine=platform.machine(),
        python_version=sys.version_info[:2],
        active_prefix=Path(sys.prefix),
        expected_prefix=EXPECTED_VENV,
        disk_free_bytes=shutil.disk_usage(REPO_ROOT).free,
        free_percent=free_percent,
    )
    versions = package_versions()
    for package, expected in EXPECTED_PACKAGES.items():
        actual = versions[package]
        if actual != expected:
            failures.append(f"requires {package}=={expected}, found {actual}")
    return failures, {
        "free_percent": free_percent,
        "swap_used_bytes": swap_used_bytes,
    }


def require_preflight() -> dict[str, float]:
    failures, snapshot = preflight_failures()
    if failures:
        detail = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(f"Preflight failed:\n{detail}")
    return snapshot


def validate_model_selection(model_id: str, revision: str) -> None:
    """Restrict this laptop harness to the reviewed Qwen3.5 snapshots."""
    if ALLOWED_MODEL_REVISIONS.get(model_id) != revision:
        raise ValueError(
            "model and revision must match a reviewed model snapshot under 3B"
        )


@contextmanager
def exclusive_benchmark_lock() -> Iterator[None]:
    try:
        descriptor = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise RuntimeError(
            f"another benchmark may be running; lock exists at {LOCK_PATH}"
        ) from error
    try:
        os.write(descriptor, f"{os.getpid()}\n".encode())
        os.close(descriptor)
        yield
    finally:
        LOCK_PATH.unlink(missing_ok=True)


def resolve_snapshot(
    model_id: str, revision: str, *, allow_download: bool
) -> tuple[Path, str]:
    revision = validate_revision(revision)
    os.environ["HF_HOME"] = str(MODEL_CACHE)
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from huggingface_hub import snapshot_download

    try:
        snapshot = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=MODEL_CACHE,
                local_files_only=not allow_download,
            )
        ).resolve()
    except Exception as error:
        if not allow_download:
            raise RuntimeError(
                f"model {model_id} is not in the local cache; rerun with --allow-download"
            ) from error
        raise
    resolved_revision = snapshot.name
    if resolved_revision != revision:
        raise RuntimeError(
            f"requested model revision {revision}, resolved {resolved_revision}"
        )
    return snapshot, resolved_revision


def safe_output_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    results_root = RESULTS_DIR.resolve()
    if results_root not in path.parents:
        raise ValueError(f"output must be inside {RESULTS_DIR}")
    if path.suffix != ".json":
        raise ValueError("output must use a .json extension")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def redact_local_paths(text: str) -> str:
    return text.replace(str(REPO_ROOT), "<repo>").replace(str(Path.home()), "<home>")


def _stop_child(process: subprocess.Popen[str]) -> str:
    """Terminate and reap a supervised child, escalating only when necessary."""
    if process.poll() is None:
        process.terminate()
    try:
        output, _ = process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
    return output


def _record_telemetry_error(errors: list[str], name: str, error: Exception) -> None:
    """Record a stable failure category without retaining command output or paths."""
    errors.append(f"{name}: {type(error).__name__}")


def safe_telemetry_text(text: str) -> str:
    """Retain diagnostic text while excluding common private identifiers and paths."""
    text = PRIVATE_TELEMETRY_PATH.sub("<redacted-path>", text)
    text = TELEMETRY_UUID.sub("<redacted-uuid>", text)
    return TELEMETRY_SERIAL.sub(r"\1<redacted>", text)


def _capture_host_boundary(errors: list[str]) -> dict[str, Any]:
    """Collect one optional, read-only host snapshot without affecting safety."""
    snapshot: dict[str, Any] = {
        "vm_stat": None,
        "thermal": None,
        "power": None,
    }
    for name, command, parser in (
        ("vm_stat", ["vm_stat"], parse_vm_stat),
        ("thermal", ["pmset", "-g", "therm"], safe_telemetry_text),
        ("power", ["pmset", "-g", "batt"], safe_telemetry_text),
    ):
        try:
            snapshot[name] = parser(
                checked_output(command, timeout=OPTIONAL_TELEMETRY_TIMEOUT_SECONDS)
            )
        except Exception as error:
            _record_telemetry_error(errors, name, error)
    return snapshot


def _capture_process_sample(
    process: subprocess.Popen[str], telemetry: dict[str, Any]
) -> None:
    """Sample an optional child process metric without changing supervision."""
    if process.poll() is not None:
        return
    try:
        sample = parse_process_snapshot(
            checked_output(
                ["ps", "-o", "rss=,vsz=,%cpu=", "-p", str(process.pid)],
                timeout=OPTIONAL_TELEMETRY_TIMEOUT_SECONDS,
            )
        )
    except Exception as error:
        if process.poll() is None:
            _record_telemetry_error(telemetry["telemetry_errors"], "process", error)
        return
    telemetry["sample_count"] += 1
    for maximum, field in (
        ("max_rss_bytes", "rss_bytes"),
        ("max_vsz_bytes", "vsz_bytes"),
        ("max_cpu_percent", "cpu_percent"),
    ):
        current = telemetry[maximum]
        telemetry[maximum] = sample[field] if current is None else max(current, sample[field])


def supervise(
    command: list[str],
    initial_swap_bytes: float,
    *,
    max_seconds: float,
    poll_seconds: float = 2.0,
    capture_host_metrics: bool = False,
) -> tuple[str, dict[str, Any]]:
    if not 0 < max_seconds <= MAX_RUN_SECONDS or poll_seconds <= 0:
        raise ValueError(
            f"max_seconds must be between 0 and {MAX_RUN_SECONDS:g}; "
            "poll_seconds must be positive"
        )
    host_telemetry: dict[str, Any] | None = None
    if capture_host_metrics:
        telemetry_errors: list[str] = []
        initial_host = _capture_host_boundary(telemetry_errors)
        host_telemetry = {
            "initial_vm_stat": initial_host["vm_stat"],
            "final_vm_stat": None,
            "vm_stat_delta": None,
            "initial_thermal": initial_host["thermal"],
            "final_thermal": None,
            "initial_power": initial_host["power"],
            "final_power": None,
            "max_rss_bytes": None,
            "max_vsz_bytes": None,
            "max_cpu_percent": None,
            "sample_count": 0,
            "telemetry_errors": telemetry_errors,
        }

    environment = os.environ.copy()
    environment["HF_HOME"] = str(MODEL_CACHE)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment,
    )
    started_at = time.monotonic()
    minimum_free_percent = 100.0
    maximum_swap_bytes = initial_swap_bytes
    output = ""

    try:
        if host_telemetry is not None:
            _capture_process_sample(process, host_telemetry)
        while True:
            elapsed = time.monotonic() - started_at
            remaining = max_seconds - elapsed
            if remaining <= 0:
                output = _stop_child(process)
                raise RuntimeError(
                    f"benchmark stopped after reaching the {max_seconds:g}-second "
                    f"time limit\n{output}"
                )
            try:
                output, _ = process.communicate(timeout=min(poll_seconds, remaining))
                break
            except subprocess.TimeoutExpired:
                try:
                    free_percent, swap_used_bytes = safety_snapshot()
                except Exception as error:
                    output = _stop_child(process)
                    raise RuntimeError(
                        f"safety monitoring failed; child was stopped: {error}\n{output}"
                    ) from error
                minimum_free_percent = min(minimum_free_percent, free_percent)
                maximum_swap_bytes = max(maximum_swap_bytes, swap_used_bytes)
                reason = safety_stop_reason(
                    initial_swap_bytes=initial_swap_bytes,
                    current_swap_bytes=swap_used_bytes,
                    free_percent=free_percent,
                )
                if reason is not None:
                    output = _stop_child(process)
                    raise RuntimeError(
                        f"benchmark stopped for safety: {reason}\n{output}"
                    )
                if host_telemetry is not None:
                    _capture_process_sample(process, host_telemetry)

        final_free_percent, final_swap_bytes = safety_snapshot()
        minimum_free_percent = min(minimum_free_percent, final_free_percent)
        maximum_swap_bytes = max(maximum_swap_bytes, final_swap_bytes)
        if host_telemetry is not None:
            final_host = _capture_host_boundary(host_telemetry["telemetry_errors"])
            host_telemetry["final_vm_stat"] = final_host["vm_stat"]
            host_telemetry["final_thermal"] = final_host["thermal"]
            host_telemetry["final_power"] = final_host["power"]
            if initial_host["vm_stat"] is not None and final_host["vm_stat"] is not None:
                try:
                    host_telemetry["vm_stat_delta"] = vm_stat_delta(
                        initial_host["vm_stat"], final_host["vm_stat"]
                    )
                except Exception as error:
                    _record_telemetry_error(
                        host_telemetry["telemetry_errors"], "vm_stat_delta", error
                    )

        if process.returncode != 0:
            raise RuntimeError(
                f"benchmark child exited with status {process.returncode}\n{output}"
            )
    except BaseException:
        if process.poll() is None:
            _stop_child(process)
        raise
    safety: dict[str, Any] = {
        "initial_swap_bytes": initial_swap_bytes,
        "maximum_swap_bytes": maximum_swap_bytes,
        "swap_growth_bytes": maximum_swap_bytes - initial_swap_bytes,
        "minimum_free_percent": minimum_free_percent,
        "memory_floor_percent": 10.0,
        "swap_growth_limit_bytes": float(GIB),
        "mlx_memory_guideline_bytes": float(10 * GIB),
        "maximum_run_seconds": float(max_seconds),
    }
    if host_telemetry is not None:
        safety["host_telemetry"] = host_telemetry
    return output, safety


def public_command(
    label: str,
    model_id: str,
    revision: str,
    prompt_tokens: int,
    generation_tokens: int,
    trials: int,
    delay_seconds: int,
    max_seconds: float,
    output_path: Path,
) -> list[str]:
    return [
        ".venv/bin/python",
        "experiments/mlx-qwen-tps/bench.py",
        "run",
        "--label",
        label,
        "--model",
        model_id,
        "--revision",
        revision,
        "--prompt-tokens",
        str(prompt_tokens),
        "--generation-tokens",
        str(generation_tokens),
        "--trials",
        str(trials),
        "--delay",
        str(delay_seconds),
        "--max-seconds",
        f"{max_seconds:g}",
        "--allow-download",
        "--output",
        str(output_path.relative_to(REPO_ROOT)),
    ]


def public_quality_command(args: argparse.Namespace, output_path: Path) -> list[str]:
    return [
        ".venv/bin/python",
        "experiments/mlx-qwen-tps/bench.py",
        "quality",
        "--label",
        args.label,
        "--model",
        args.model,
        "--revision",
        args.revision,
        "--max-tokens",
        str(args.max_tokens),
        "--seed",
        str(args.seed),
        "--max-seconds",
        f"{args.max_seconds:g}",
        "--allow-download",
        "--output",
        str(output_path.relative_to(REPO_ROOT)),
    ]


def run_benchmark(args: argparse.Namespace) -> None:
    if not LABEL_PATTERN.fullmatch(args.label):
        raise ValueError("label must contain lowercase letters, numbers and hyphens")
    if args.trials != 3:
        raise ValueError("this fixed protocol requires exactly three measured trials")
    revision = validate_revision(args.revision)
    validate_model_selection(args.model, revision)
    output_path = safe_output_path(args.output)
    initial = require_preflight()
    with exclusive_benchmark_lock():
        snapshot_path, resolved_revision = resolve_snapshot(
            args.model, revision, allow_download=args.allow_download
        )
        command = build_worker_command(
            python_path=EXPECTED_VENV / "bin" / "python",
            worker_path=WORKER_PATH,
            snapshot_path=snapshot_path,
            prompt_tokens=args.prompt_tokens,
            generation_tokens=args.generation_tokens,
            trials=args.trials,
            delay_seconds=args.delay,
            memory_limit_gib=10,
        )
        print(
            f"Running {args.label}: one warm-up and {args.trials} measured trials "
            "in a single child process"
        )
        raw_output, safety = supervise(
            command,
            initial["swap_used_bytes"],
            max_seconds=args.max_seconds,
        )

    trials = parse_benchmark_trials(raw_output)
    validate_trial_sequence(trials, expected_trials=3)
    record = build_result_record(
        label=args.label,
        model_id=args.model,
        revision=resolved_revision,
        prompt_tokens=args.prompt_tokens,
        generation_tokens=args.generation_tokens,
        command=public_command(
            args.label,
            args.model,
            resolved_revision,
            args.prompt_tokens,
            args.generation_tokens,
            args.trials,
            args.delay,
            args.max_seconds,
            output_path,
        ),
        environment=collect_environment(),
        trials=trials,
        safety=safety,
        raw_output=redact_local_paths(raw_output),
    )
    write_json_exclusive(output_path, record)
    median = record["summary"]["generation_tps"]["median"]
    print(f"Saved {output_path.relative_to(REPO_ROOT)}")
    print(f"Median generation TPS: {median:.3f}")


def run_quality(args: argparse.Namespace) -> None:
    if not LABEL_PATTERN.fullmatch(args.label):
        raise ValueError("label must contain lowercase letters, numbers and hyphens")
    revision = validate_revision(args.revision)
    validate_model_selection(args.model, revision)
    output_path = safe_output_path(args.output)
    initial = require_preflight()
    with exclusive_benchmark_lock():
        snapshot_path, resolved_revision = resolve_snapshot(
            args.model, revision, allow_download=args.allow_download
        )
        command = [
            str(EXPECTED_VENV / "bin" / "python"),
            str(QUALITY_WORKER_PATH),
            "--memory-limit-gib",
            "10",
            "--model",
            str(snapshot_path),
            "--prompts",
            str(PROMPTS_PATH),
            "--max-tokens",
            str(args.max_tokens),
            "--seed",
            str(args.seed),
        ]
        print(f"Running fixed quality prompts for {args.label} in one child process")
        raw_output, safety = supervise(
            command,
            initial["swap_used_bytes"],
            max_seconds=args.max_seconds,
        )

    payload = parse_quality_payload(raw_output)
    payload.update(
        {
            "schema_version": 1,
            "label": args.label,
            "model": {"id": args.model, "revision": resolved_revision},
            "command": public_quality_command(args, output_path),
            "environment": collect_environment(),
            "safety": safety,
        }
    )
    write_json_exclusive(output_path, payload)
    print(f"Saved {output_path.relative_to(REPO_ROOT)}")


def print_preflight() -> None:
    failures, snapshot = preflight_failures()
    payload = {"ok": not failures, "failures": failures, "snapshot": snapshot}
    print(json.dumps(payload, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a guarded, serial wrapper around mlx_lm.benchmark"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="check the Mac without loading MLX")

    run = subparsers.add_parser("run", help="run one benchmark configuration")
    run.add_argument("--label", required=True)
    run.add_argument("--model", choices=tuple(ALLOWED_MODEL_REVISIONS), required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--prompt-tokens", type=int, choices=(512, 2048, 4096), default=2048)
    run.add_argument("--generation-tokens", type=int, choices=(128,), default=128)
    run.add_argument("--trials", type=int, choices=(3,), default=3)
    run.add_argument("--delay", type=int, default=5)
    run.add_argument("--max-seconds", type=float, default=600)
    run.add_argument("--allow-download", action="store_true")

    quality = subparsers.add_parser(
        "quality", help="generate fixed, untimed output samples"
    )
    quality.add_argument("--label", required=True)
    quality.add_argument(
        "--model", choices=tuple(ALLOWED_MODEL_REVISIONS), required=True
    )
    quality.add_argument("--revision", required=True)
    quality.add_argument("--output", required=True)
    quality.add_argument("--max-tokens", type=int, choices=(128, 256), default=128)
    quality.add_argument("--seed", type=int, default=7)
    quality.add_argument("--max-seconds", type=float, default=600)
    quality.add_argument("--allow-download", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            print_preflight()
        elif args.command == "run":
            run_benchmark(args)
        else:
            run_quality(args)
    except (FileExistsError, RuntimeError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
