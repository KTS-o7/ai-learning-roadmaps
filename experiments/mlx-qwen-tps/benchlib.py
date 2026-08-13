"""Pure parsing, statistics and safety decisions for the MLX experiment."""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Any


GIB = 1024**3
MIN_FREE_PERCENT = 10.0
MAX_SWAP_GROWTH_BYTES = GIB
MIN_DISK_FREE_BYTES = 10 * GIB

_TRIAL_LINE = re.compile(r"^Trial (?P<trial>\d+):\s+(?P<metrics>.+)$")
_MODEL_REVISION = re.compile(r"^[0-9a-f]{40}$")
_FREE_PERCENT = re.compile(
    r"System-wide memory free percentage:\s*(?P<percent>\d+(?:\.\d+)?)%"
)
_SWAP_USED = re.compile(
    r"\bused\s*=\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[KMGT])\b",
    re.IGNORECASE,
)

_BENCHMARK_FIELDS = {
    "prompt_tps": "prompt_tps",
    "generation_tps": "generation_tps",
    "peak_memory": "peak_memory_gb",
    "total_time": "total_time_seconds",
}


def parse_benchmark_trials(output: str) -> list[dict[str, float]]:
    """Parse per-trial metrics printed by mlx_lm.benchmark."""
    trials: list[dict[str, float]] = []
    for line in output.splitlines():
        match = _TRIAL_LINE.match(line.strip())
        if not match:
            continue

        raw_metrics: dict[str, float] = {}
        for item in match.group("metrics").split(","):
            name, separator, raw_value = item.strip().partition("=")
            if not separator:
                raise ValueError(f"Malformed benchmark metric: {item!r}")
            try:
                value = float(raw_value)
            except ValueError as error:
                raise ValueError(f"Benchmark metric {name!r} is not numeric") from error
            if not math.isfinite(value):
                raise ValueError(f"Benchmark metric {name!r} must be finite")
            raw_metrics[name] = value

        missing = set(_BENCHMARK_FIELDS) - set(raw_metrics)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"Benchmark trial is missing: {names}")

        trial: dict[str, float] = {"trial": int(match.group("trial"))}
        trial.update(
            {
                output_name: raw_metrics[input_name]
                for input_name, output_name in _BENCHMARK_FIELDS.items()
            }
        )
        trials.append(trial)

    if not trials:
        raise ValueError("No benchmark trial lines found")
    return trials


def validate_trial_sequence(
    trials: list[dict[str, float]], *, expected_trials: int
) -> None:
    """Require the fixed number of measured trials in their released order."""
    expected = list(range(1, expected_trials + 1))
    actual = [int(trial["trial"]) for trial in trials]
    if actual != expected:
        raise ValueError(f"invalid trial sequence: expected {expected}, found {actual}")


def validate_revision(revision: str) -> str:
    """Require an immutable Hugging Face commit SHA rather than a moving ref."""
    if not _MODEL_REVISION.fullmatch(revision):
        raise ValueError("revision must be a lowercase 40-character commit SHA")
    return revision


def write_json_exclusive(path: Path, payload: Any) -> None:
    """Create a JSON result exactly once, failing if another run won the race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as result_file:
        json.dump(
            payload,
            result_file,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        result_file.write("\n")


def summarize_trials(
    trials: list[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Summarize every released benchmark metric across measured trials."""
    if not trials:
        raise ValueError("At least one trial is required")

    summary: dict[str, dict[str, float]] = {}
    for metric in _BENCHMARK_FIELDS.values():
        values = [float(trial[metric]) for trial in trials]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Trial metric {metric!r} must be finite")
        summary[metric] = {
            "median": statistics.median(values),
            "mean": statistics.mean(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }
    return summary


def percent_change(baseline: float, candidate: float) -> float:
    """Return candidate change relative to a non-zero baseline."""
    if not math.isfinite(baseline) or not math.isfinite(candidate):
        raise ValueError("Values must be finite")
    if baseline == 0:
        raise ValueError("Baseline must be non-zero")
    return (candidate - baseline) / baseline * 100


def parse_free_percent(output: str) -> float:
    """Parse the free-memory percentage from `memory_pressure -Q`."""
    match = _FREE_PERCENT.search(output)
    if not match:
        raise ValueError("Could not find a free percentage in memory_pressure output")
    return float(match.group("percent"))


def parse_swap_used_bytes(output: str) -> float:
    """Parse used swap from `sysctl vm.swapusage`."""
    match = _SWAP_USED.search(output)
    if not match:
        raise ValueError("Could not find used swap in sysctl output")
    multipliers = {
        "K": 1024,
        "M": 1024**2,
        "G": 1024**3,
        "T": 1024**4,
    }
    return float(match.group("value")) * multipliers[match.group("unit").upper()]


def safety_stop_reason(
    *,
    initial_swap_bytes: float,
    current_swap_bytes: float,
    free_percent: float,
    min_free_percent: float = MIN_FREE_PERCENT,
    max_swap_growth_bytes: float = MAX_SWAP_GROWTH_BYTES,
) -> str | None:
    """Return why a run must stop, or None when the snapshot is safe."""
    if free_percent < min_free_percent:
        return (
            f"free memory fell to {free_percent:.1f}% "
            f"(floor {min_free_percent:.1f}%)"
        )
    swap_growth = current_swap_bytes - initial_swap_bytes
    if swap_growth > max_swap_growth_bytes:
        return (
            f"swap grew by {swap_growth / GIB:.2f} GiB "
            f"(limit {max_swap_growth_bytes / GIB:.2f} GiB)"
        )
    return None


def build_worker_command(
    *,
    python_path: Path,
    worker_path: Path,
    snapshot_path: Path,
    prompt_tokens: int,
    generation_tokens: int,
    trials: int,
    delay_seconds: int,
    memory_limit_gib: int,
) -> list[str]:
    """Build the serial child command around the released benchmark CLI."""
    positive_values = {
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "trials": trials,
        "memory_limit_gib": memory_limit_gib,
    }
    invalid = [name for name, value in positive_values.items() if value <= 0]
    if invalid:
        raise ValueError(f"Values must be positive: {', '.join(invalid)}")
    if delay_seconds < 0:
        raise ValueError("delay_seconds cannot be negative")

    return [
        str(python_path),
        str(worker_path),
        "--memory-limit-gib",
        str(memory_limit_gib),
        "--model",
        str(snapshot_path),
        "-p",
        str(prompt_tokens),
        "-g",
        str(generation_tokens),
        "-b",
        "1",
        "-n",
        str(trials),
        "--delay",
        str(delay_seconds),
    ]


def build_result_record(
    *,
    label: str,
    model_id: str,
    revision: str,
    prompt_tokens: int,
    generation_tokens: int,
    command: list[str],
    environment: dict[str, str],
    trials: list[dict[str, float]],
    safety: dict[str, float],
    raw_output: str,
) -> dict[str, Any]:
    """Build the complete, JSON-safe record for one benchmark configuration."""
    if not label or not model_id or not revision:
        raise ValueError("label, model_id and revision are required")
    validate_revision(revision)
    return {
        "schema_version": 1,
        "label": label,
        "model": {"id": model_id, "revision": revision},
        "controls": {
            "prompt_tokens": prompt_tokens,
            "generation_tokens": generation_tokens,
            "batch_size": 1,
            "warmup_runs": 1,
            "measured_trials": len(trials),
        },
        "command": command,
        "environment": environment,
        "safety": safety,
        "trials": trials,
        "summary": summarize_trials(trials),
        "raw_output": raw_output,
    }


def validate_preflight(
    *,
    system: str,
    machine: str,
    python_version: tuple[int, int],
    active_prefix: Path,
    expected_prefix: Path,
    disk_free_bytes: int,
    free_percent: float,
) -> list[str]:
    """Return every reason the host is unsafe or irreproducible for this lab."""
    failures: list[str] = []
    if (system, machine) != ("Darwin", "arm64"):
        failures.append(f"requires Darwin arm64, found {system} {machine}")
    if python_version != (3, 12):
        failures.append(
            f"requires Python 3.12, found {python_version[0]}.{python_version[1]}"
        )
    if active_prefix.resolve() != expected_prefix.resolve():
        failures.append(
            f"activate the repository .venv at {expected_prefix}, found {active_prefix}"
        )
    if disk_free_bytes < MIN_DISK_FREE_BYTES:
        failures.append(
            f"requires at least 10 GiB free disk, found {disk_free_bytes / GIB:.1f} GiB"
        )
    if free_percent < MIN_FREE_PERCENT:
        failures.append(
            f"requires at least {MIN_FREE_PERCENT:.0f}% free memory, "
            f"found {free_percent:.1f}%"
        )
    return failures


def load_quality_prompts(path: Path) -> list[dict[str, Any]]:
    """Load and validate the fixed, non-sensitive quality prompt set."""
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on prompt line {line_number}") from error
        prompt_id = item.get("id")
        prompt = item.get("prompt")
        checks = item.get("checks")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ValueError(f"prompt line {line_number} requires a non-empty id")
        if prompt_id in seen_ids:
            raise ValueError(f"duplicate prompt id: {prompt_id}")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"prompt {prompt_id!r} requires non-empty text")
        if not isinstance(checks, list) or not checks or not all(
            isinstance(check, str) and check for check in checks
        ):
            raise ValueError(f"prompt {prompt_id!r} requires non-empty checks")
        seen_ids.add(prompt_id)
        prompts.append({"id": prompt_id, "prompt": prompt, "checks": checks})
    if not prompts:
        raise ValueError("prompt file contains no prompts")
    return prompts


def parse_quality_payload(output: str) -> dict[str, Any]:
    """Extract the marked JSON payload from a supervised quality worker."""
    marker = "QUALITY_JSON="
    lines = [line for line in output.splitlines() if line.startswith(marker)]
    if len(lines) != 1:
        raise ValueError(f"expected one {marker} line, found {len(lines)}")
    try:
        payload = json.loads(lines[0][len(marker) :])
    except json.JSONDecodeError as error:
        raise ValueError("quality worker returned invalid JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise ValueError("quality payload must contain a samples list")
    return payload
