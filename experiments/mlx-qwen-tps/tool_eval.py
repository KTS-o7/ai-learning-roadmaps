#!/usr/bin/env python3
"""Guard the serial MLX structured-output worker and create immutable evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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
from benchlib import (
    GIB,
    MAX_SWAP_GROWTH_BYTES,
    MIN_FREE_PERCENT,
    validate_revision,
    vm_stat_delta,
    write_json_exclusive,
)
from tool_eval_lib import (
    load_cases,
    parse_tool_eval_payload,
    extract_tool_envelope,
    score_instruction,
    score_structured,
    score_tool,
    sha256_file,
    validate_case_bundle,
)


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
_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_ATTEMPT_NUMBERS = (
    "template_seconds", "tokenize_seconds", "prompt_tokens", "generated_tokens",
    "total_tokens", "inference_seconds", "total_seconds", "output_characters",
    "mlx_active_before_bytes", "mlx_cache_before_bytes", "mlx_peak_bytes",
    "mlx_active_after_bytes", "mlx_cache_after_bytes",
)
_ATTEMPT_OPTIONAL_NUMBERS = (
    "ttft_seconds", "prompt_to_first_token_seconds", "prompt_tps",
    "generation_tps", "decode_seconds", "decode_tps",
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


def source_hashes_at_commit(
    commit: str, recorded_hashes: dict[str, str]
) -> dict[str, str]:
    """Hash only allowlisted evaluator files from an immutable local Git commit."""
    if not isinstance(commit, str) or not _COMMIT_SHA.fullmatch(commit):
        raise ValueError("evaluator commit must be a lowercase 40-character SHA")
    allowed = {path.name: path for path in SOURCE_PATHS}
    if not isinstance(recorded_hashes, dict) or set(recorded_hashes) != set(allowed):
        raise ValueError("recorded source hashes must name exactly the allowlisted files")
    if not all(
        isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
        for digest in recorded_hashes.values()
    ):
        raise ValueError("recorded source hashes must be SHA-256 digests")
    repository = EXPERIMENT_DIR.parents[1]
    try:
        subprocess.run(
            ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
            cwd=repository, check=True, capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError("recorded evaluator commit is unreachable") from error
    try:
        ancestry = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=repository, check=False, capture_output=True,
        )
    except OSError as error:
        raise ValueError("could not verify recorded evaluator commit ancestry") from error
    if ancestry.returncode == 1:
        raise ValueError("recorded evaluator commit is not an ancestor of HEAD")
    if ancestry.returncode != 0:
        raise ValueError("could not verify recorded evaluator commit ancestry")
    hashes: dict[str, str] = {}
    for name, path in allowed.items():
        relative_path = path.relative_to(repository).as_posix()
        try:
            blob = subprocess.run(
                ["git", "show", f"{commit}:{relative_path}"],
                cwd=repository, check=True, capture_output=True,
            ).stdout
        except subprocess.CalledProcessError as error:
            raise ValueError(f"recorded evaluator commit is missing {name}") from error
        hashes[name] = hashlib.sha256(blob).hexdigest()
    return hashes


def resolve_evaluation_snapshot(model_id: str, revision: str) -> tuple[Path, str]:
    """Resolve only an already-cached snapshot for the fixed evaluation."""
    return resolve_snapshot(model_id, revision, allow_download=False)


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


def _finite_nonnegative(value: Any, label: str, *, integer: bool = False) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    if integer and type(value) is not int:
        raise ValueError(f"{label} must be a non-negative integer")


def _typed_json_equal(left: Any, right: Any) -> bool:
    """Compare evidence values without accepting bool/int or int/float aliases."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _typed_json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _typed_json_equal(item, right[index]) for index, item in enumerate(left)
        )
    return left == right


def _tool_score_from_evidence(
    case: dict[str, Any], call: dict[str, Any] | None, output: str,
    final_output: str | None, *, include_final: bool,
) -> dict[str, Any]:
    """Reproduce worker tool scoring without importing a tokenizer or model."""
    if case["must_call"]:
        score = score_tool(case, call, final_output, include_final=include_final)
    else:
        score = score_tool(case, call, output)
    if call is None and "<tool_call" in output:
        score["failure_codes"].append("tool_envelope")
        score["strict_pass"] = False
    return score


def _expected_score(
    case: dict[str, Any], *, output: str, call: dict[str, Any] | None,
    final_output: str | None, include_final: bool,
) -> dict[str, Any]:
    if case["track"] == "structured_output":
        return score_structured(case, output)
    if case["track"] == "instruction_faithfulness":
        return score_instruction(case, output)
    return _tool_score_from_evidence(
        case, call, output, final_output, include_final=include_final
    )


def validate_run_metadata(payload: dict[str, Any], *, final_layer: bool) -> None:
    """Require worker timing metadata before and after parent record binding."""
    _finite_nonnegative(payload.get("model_load_seconds"), "model_load_seconds")
    warmup = payload.get("warmup")
    if not isinstance(warmup, dict) or set(warmup) != {"seconds", "max_tokens"}:
        raise ValueError("warmup must contain exactly seconds and max_tokens")
    _finite_nonnegative(warmup["seconds"], "warmup seconds")
    if type(warmup["max_tokens"]) is not int or warmup["max_tokens"] != 1:
        raise ValueError("warmup max_tokens must equal 1")
    if final_layer and not isinstance(payload.get("worker_log"), str):
        raise ValueError("raw evidence worker_log must be text")


def _validate_attempt(attempt: Any, *, case_id: str, index: int) -> None:
    if not isinstance(attempt, dict):
        raise ValueError(f"case {case_id} attempt {index} must be an object")
    phase = attempt.get("phase")
    if phase not in ("raw", "retry", "final"):
        raise ValueError(f"case {case_id} attempt {index} has an invalid phase")
    if not isinstance(attempt.get("output"), str):
        raise ValueError(f"case {case_id} attempt {index} output must be text")
    for name in _ATTEMPT_NUMBERS:
        _finite_nonnegative(attempt.get(name), f"case {case_id} attempt {index} {name}", integer=name.endswith(("_tokens", "_characters", "_bytes")))
    for name in _ATTEMPT_OPTIONAL_NUMBERS:
        value = attempt.get(name)
        if value is not None:
            _finite_nonnegative(value, f"case {case_id} attempt {index} {name}")
    if attempt["total_tokens"] != attempt["prompt_tokens"] + attempt["generated_tokens"]:
        raise ValueError(f"case {case_id} attempt {index} total_tokens is inconsistent")
    if attempt["output_characters"] != len(attempt["output"]):
        raise ValueError(f"case {case_id} attempt {index} output_characters is inconsistent")
    component_seconds = attempt["template_seconds"] + attempt["tokenize_seconds"] + attempt["inference_seconds"]
    if attempt["total_seconds"] + 1e-12 < component_seconds:
        raise ValueError(f"case {case_id} attempt {index} total_seconds is inconsistent")
    if attempt.get("finish_reason") is not None and not isinstance(attempt.get("finish_reason"), str):
        raise ValueError(f"case {case_id} attempt {index} finish_reason must be text or null")


def validate_evaluation_cases(results: Any, *, cases: list[dict[str, Any]]) -> None:
    """Validate complete typed per-case evidence shared by parent and analyzer."""
    if not isinstance(results, list) or len(results) != MAX_CASES:
        raise ValueError("worker payload must contain exactly 120 cases")
    expected_ids = [case["id"] for case in cases]
    actual_ids = [result.get("id") if isinstance(result, dict) else None for result in results]
    if actual_ids != expected_ids:
        raise ValueError("worker payload case IDs do not match the frozen bundle")
    for result, case in zip(results, cases, strict=True):
        if not isinstance(result, dict):
            raise ValueError("worker payload case result must be an object")
        case_id = case["id"]
        if result.get("track") != case["track"] or result.get("target_tokens") != case["target_tokens"]:
            raise ValueError("worker payload case metadata does not match frozen bundle")
        for name in ("raw_output", "guarded_output"):
            if not isinstance(result.get(name), str):
                raise ValueError(f"case {case_id} {name} must be text")
        if result.get("final_output") is not None and not isinstance(result.get("final_output"), str):
            raise ValueError(f"case {case_id} final_output must be text or null")
        for name in ("raw_call", "guarded_call"):
            call = result.get(name)
            if call is not None and (
                not isinstance(call, dict)
                or not isinstance(call.get("name"), str)
                or not isinstance(call.get("arguments"), dict)
            ):
                raise ValueError(f"case {case_id} {name} must be a parsed call object or null")
        for call_name, output_name in (("raw_call", "raw_output"), ("guarded_call", "guarded_output")):
            call = result[call_name]
            output = result[output_name]
            if call is not None:
                try:
                    inner = extract_tool_envelope(output)
                except ValueError as error:
                    raise ValueError(f"case {case_id} {call_name} requires one exact tool-call envelope") from error
                from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call
                try:
                    parsed = parse_tool_call(inner, case["tools"])
                except ValueError as error:
                    raise ValueError(f"case {case_id} {call_name} native parser failed") from error
                if not _typed_json_equal(parsed, call):
                    raise ValueError(f"case {case_id} {call_name} does not match native parser output")
            # A null call with markup is allowed here: the native inner parser
            # can reject an otherwise exact outer envelope.  The deterministic
            # score reconstruction below then requires tool_envelope failure.
            elif "<tool_call" in output:
                try:
                    inner = extract_tool_envelope(output)
                except ValueError:
                    pass
                else:
                    from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call
                    try:
                        parse_tool_call(inner, case["tools"])
                    except ValueError:
                        pass
                    else:
                        raise ValueError(f"case {case_id} {call_name} is missing native parser output")
        for score_name in ("raw_score", "guarded_score"):
            score = result.get(score_name)
            if not isinstance(score, dict) or type(score.get("strict_pass")) is not bool:
                raise ValueError(f"worker payload {score_name} must contain boolean strict_pass")
        render = result.get("render")
        if not isinstance(render, dict):
            raise ValueError(f"case {case_id} render metadata is required")
        prompt_tokens = render.get("prompt_tokens")
        target = case["target_tokens"]
        if type(prompt_tokens) is not int or not target <= prompt_tokens <= target + 64 or prompt_tokens > 4160:
            raise ValueError(f"case {case_id} rendered prompt is outside its bounded bucket")
        if not isinstance(render.get("rendered_prompt_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", render["rendered_prompt_sha256"]):
            raise ValueError(f"case {case_id} rendered prompt hash is invalid")
        _finite_nonnegative(render.get("template_seconds"), f"case {case_id} render template_seconds")
        _finite_nonnegative(render.get("filler_records"), f"case {case_id} filler_records", integer=True)
        _finite_nonnegative(result.get("elapsed_seconds"), f"case {case_id} elapsed_seconds")
        attempts = result.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError(f"case {case_id} attempts are required")
        for index, attempt in enumerate(attempts):
            _validate_attempt(attempt, case_id=case_id, index=index)
        phases = [attempt["phase"] for attempt in attempts]
        allowed_phases = (
            ["raw"], ["raw", "retry"], ["raw", "final"],
            ["raw", "retry", "final"],
        )
        if phases not in allowed_phases:
            raise ValueError(f"case {case_id} attempt phases are inconsistent")
        if result.get("attempt_count") != len(attempts) or result.get("retry_count") != phases.count("retry"):
            raise ValueError(f"case {case_id} retry or attempt count is inconsistent")
        if result["retry_count"] not in (0, 1) or (
            result["retry_count"] == 0 and result.get("retry_reason") is not None
        ) or (
            result["retry_count"] == 1 and not isinstance(result.get("retry_reason"), str)
        ):
            raise ValueError(f"case {case_id} retry reason is inconsistent")
        if result["raw_output"] != attempts[0]["output"]:
            raise ValueError(f"case {case_id} raw_output does not match the raw attempt")
        guarded_attempt = next((attempt for attempt in attempts if attempt["phase"] == "retry"), attempts[0])
        if result["guarded_output"] != guarded_attempt["output"]:
            raise ValueError(f"case {case_id} guarded_output does not match its attempt")
        final_attempt = next((attempt for attempt in attempts if attempt["phase"] == "final"), None)
        if (final_attempt is None) != (result["final_output"] is None) or (final_attempt is not None and result["final_output"] != final_attempt["output"]):
            raise ValueError(f"case {case_id} final_output does not match its attempt")
        # Retry is governed by the initial response before any grounded final
        # turn.  Stored raw_score can include that final answer for a correct
        # must-call workflow, so it is deliberately not used as the signal.
        raw_pre_final = _expected_score(
            case, output=result["raw_output"], call=result["raw_call"],
            final_output=None, include_final=False,
        )
        expected_retry = not raw_pre_final["strict_pass"]
        if result["retry_count"] != int(expected_retry):
            raise ValueError(f"case {case_id} retry does not match its raw pre-final score")
        guarded_pre_final = _expected_score(
            case, output=result["guarded_output"], call=result["guarded_call"],
            final_output=None, include_final=False,
        )
        expected_final = (
            case["track"] == "tool_calling"
            and case["must_call"]
            and guarded_pre_final["call_pass"]
        )
        if (final_attempt is not None) != expected_final:
            raise ValueError(f"case {case_id} final attempt does not match its guarded call")
        if final_attempt is not None:
            if case["track"] != "tool_calling" or not case["must_call"]:
                raise ValueError(f"case {case_id} final attempt is only valid for required tools")
            if not guarded_pre_final["call_pass"]:
                raise ValueError(f"case {case_id} final attempt lacks a correct checked call")
        raw_include_final = final_attempt is not None and result["retry_count"] == 0
        expected_raw = _expected_score(
            case, output=result["raw_output"], call=result["raw_call"],
            final_output=result["final_output"], include_final=raw_include_final,
        )
        expected_guarded = _expected_score(
            case, output=result["guarded_output"], call=result["guarded_call"],
            final_output=result["final_output"], include_final=final_attempt is not None,
        )
        if not _typed_json_equal(result["raw_score"], expected_raw):
            raise ValueError(f"case {case_id} raw_score does not match deterministic scoring")
        if not _typed_json_equal(result["guarded_score"], expected_guarded):
            raise ValueError(f"case {case_id} guarded_score does not match deterministic scoring")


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
    validate_run_metadata(payload, final_layer=False)
    child_sources = payload.get("source_hashes")
    for name in ("tool_eval_worker.py", "tool_eval_lib.py"):
        if not isinstance(child_sources, dict) or child_sources.get(name) != expected_source_hashes[name]:
            raise ValueError(f"worker payload source hash mismatch for {name}")
    validate_evaluation_cases(payload.get("cases"), cases=cases)


def validate_raw_payload(
    payload: dict[str, Any], *, cases: list[dict[str, Any]], case_hash: str,
    filler_hash: str, expected_source_hashes: dict[str, str],
) -> None:
    """Validate immutable parent-bound evidence before analysis or reporting."""
    if not isinstance(payload, dict) or payload.get("schema_version") != 1 or not _finite_json(payload):
        raise ValueError("raw evidence must be a finite schema_version 1 object")
    expected_settings = {
        "max_cases": MAX_CASES, "max_tokens": MAX_TOKENS,
        "max_retries": MAX_RETRIES, "memory_limit_gib": MEMORY_LIMIT_GIB,
        "batch_size": 1, "sampling": "greedy", "warmup_runs": 1,
    }
    if payload.get("settings") != expected_settings:
        raise ValueError("raw evidence settings do not match the fixed protocol")
    validate_run_metadata(payload, final_layer=True)
    if payload.get("case_bundle_sha256") != case_hash or payload.get("filler_bundle_sha256") != filler_hash:
        raise ValueError("raw evidence input hashes do not match frozen inputs")
    if payload.get("source_hashes") != expected_source_hashes:
        raise ValueError("raw evidence evaluator source hashes do not match this checkout")
    model = payload.get("model")
    if model != {"id": MODEL_ID, "revision": MODEL_REVISION}:
        raise ValueError("raw evidence model does not match the fixed protocol")
    if not isinstance(payload.get("evaluator_commit"), str) or not _COMMIT_SHA.fullmatch(payload["evaluator_commit"]):
        raise ValueError("raw evidence evaluator commit is invalid")
    if not isinstance(payload.get("label"), str) or not payload["label"]:
        raise ValueError("raw evidence label is required")
    if not isinstance(payload.get("command"), list) or not all(isinstance(item, str) for item in payload["command"]):
        raise ValueError("raw evidence command must be a string list")
    environment = payload.get("environment")
    if not isinstance(environment, dict) or not environment or not all(isinstance(key, str) and isinstance(value, str) for key, value in environment.items()):
        raise ValueError("raw evidence environment must be a non-empty string map")
    safety = payload.get("safety")
    if not isinstance(safety, dict):
        raise ValueError("raw evidence safety is required")
    for name in ("initial_swap_bytes", "maximum_swap_bytes", "swap_growth_bytes", "minimum_free_percent", "memory_floor_percent", "swap_growth_limit_bytes", "mlx_memory_guideline_bytes", "maximum_run_seconds"):
        _finite_nonnegative(safety.get(name), f"raw evidence safety {name}")
    if (
        safety["maximum_run_seconds"] != MAX_RUN_SECONDS
        or safety["memory_floor_percent"] != MIN_FREE_PERCENT
        or safety["swap_growth_limit_bytes"] != float(MAX_SWAP_GROWTH_BYTES)
        or safety["mlx_memory_guideline_bytes"] != float(MEMORY_LIMIT_GIB * GIB)
    ):
        raise ValueError("raw evidence safety limits do not match the fixed protocol")
    if safety["maximum_swap_bytes"] < safety["initial_swap_bytes"]:
        raise ValueError("raw evidence maximum swap cannot precede initial swap")
    if not math.isclose(
        safety["swap_growth_bytes"],
        safety["maximum_swap_bytes"] - safety["initial_swap_bytes"],
        rel_tol=1e-12,
        abs_tol=1e-6,
    ):
        raise ValueError("raw evidence swap growth does not match swap observations")
    if not 0 <= safety["minimum_free_percent"] <= 100:
        raise ValueError("raw evidence minimum free percent is outside its range")
    if safety["minimum_free_percent"] < safety["memory_floor_percent"]:
        raise ValueError("raw evidence completed below the memory floor")
    if safety["swap_growth_bytes"] > safety["swap_growth_limit_bytes"]:
        raise ValueError("raw evidence completed above the swap growth limit")
    telemetry = safety.get("host_telemetry")
    if not isinstance(telemetry, dict):
        raise ValueError("raw evidence host telemetry is required")
    expected_telemetry_fields = {
        "sample_count", "telemetry_errors", "max_rss_bytes", "max_vsz_bytes",
        "max_cpu_percent", "initial_thermal", "final_thermal", "initial_power",
        "final_power", "initial_vm_stat", "final_vm_stat", "vm_stat_delta",
    }
    if set(telemetry) != expected_telemetry_fields:
        raise ValueError("raw evidence host telemetry fields are incomplete")
    if type(telemetry["sample_count"]) is not int or telemetry["sample_count"] < 0:
        raise ValueError("raw evidence host telemetry sample_count is invalid")
    if not isinstance(telemetry.get("telemetry_errors"), list) or not all(isinstance(item, str) for item in telemetry["telemetry_errors"]):
        raise ValueError("raw evidence host telemetry errors are invalid")
    for name in ("max_rss_bytes", "max_vsz_bytes", "max_cpu_percent"):
        value = telemetry.get(name)
        if value is not None:
            _finite_nonnegative(
                value, f"raw evidence host telemetry {name}",
                integer=name in ("max_rss_bytes", "max_vsz_bytes"),
            )
    for name in ("initial_thermal", "final_thermal", "initial_power", "final_power"):
        value = telemetry.get(name)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"raw evidence host telemetry {name} must be text or null")
    for name in ("initial_vm_stat", "final_vm_stat", "vm_stat_delta"):
        value = telemetry.get(name)
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"raw evidence host telemetry {name} must be an object or null")
    initial_vm_stat = telemetry["initial_vm_stat"]
    final_vm_stat = telemetry["final_vm_stat"]
    for snapshot in (initial_vm_stat, final_vm_stat):
        if snapshot is not None:
            try:
                vm_stat_delta(snapshot, snapshot)
            except ValueError as error:
                raise ValueError(
                    "raw evidence host telemetry vm_stat snapshots are invalid"
                ) from error
    if initial_vm_stat is not None and final_vm_stat is not None:
        try:
            expected_delta = vm_stat_delta(initial_vm_stat, final_vm_stat)
        except ValueError as error:
            raise ValueError("raw evidence host telemetry vm_stat snapshots are invalid") from error
        if not _typed_json_equal(telemetry["vm_stat_delta"], expected_delta):
            raise ValueError("raw evidence host telemetry vm_stat delta is inconsistent")
    elif telemetry["vm_stat_delta"] is not None:
        raise ValueError("raw evidence host telemetry vm_stat delta lacks both snapshots")
    validate_evaluation_cases(payload.get("cases"), cases=cases)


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
        snapshot, resolved_revision = resolve_evaluation_snapshot(
            args.model, args.revision
        )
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
