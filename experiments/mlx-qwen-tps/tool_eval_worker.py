#!/usr/bin/env python3
"""Serial MLX worker for the fixed structured-output and tool-use evaluation.

This module intentionally delays all MLX imports until ``main``.  Its pure
rendering, parsing and state-machine helpers are exercised without loading a
model, while the parent process remains responsible for host safety limits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from tool_eval_lib import (
    build_retry_message,
    extract_tool_envelope,
    load_cases,
    score_instruction,
    score_structured,
    score_tool,
    sha256_file,
    validate_case_bundle,
)


GIB = 1024**3
MAX_MEMORY_LIMIT_GIB = 10
MAX_CASES = 120
MAX_TOKENS = 256
MAX_RETRIES = 1
MAX_PROMPT_TOKENS = 4160


def canonicalize_fillers(raw_fillers: Any) -> list[str]:
    """Validate the checked-in inert-record artifact and render canonical JSON.

    Fillers are deliberately structured records, not prompt text.  Keeping the
    checked-in objects prevents a hidden second corpus; canonical JSON gives
    their inert reference content a stable, tokenizer-visible representation.
    """
    if not isinstance(raw_fillers, list) or not raw_fillers:
        raise ValueError("fillers must be a non-empty list of inert records")
    required = {"archive", "entry", "facts"}
    canonical: list[str] = []
    for index, record in enumerate(raw_fillers):
        if not isinstance(record, dict) or set(record) != required:
            raise ValueError(f"filler {index} must contain only archive, entry and facts")
        archive, entry, facts = record["archive"], record["entry"], record["facts"]
        if not isinstance(archive, str) or not archive or not isinstance(entry, str) or not entry:
            raise ValueError(f"filler {index} archive and entry must be non-empty text")
        if not isinstance(facts, list) or not facts or not all(isinstance(fact, str) and fact for fact in facts):
            raise ValueError(f"filler {index} facts must be a non-empty list of text")
        try:
            rendered = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"filler {index} must be finite JSON") from error
        canonical.append(rendered)
    return canonical


def _token_ids(tokenizer: Any, prompt: str) -> list[Any]:
    """Tokenise through the supplied native tokenizer without model imports."""
    try:
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
    except TypeError:
        tokens = tokenizer.encode(prompt)
    return list(tokens)


def _apply_template(tokenizer: Any, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None) -> str:
    """Use Qwen's checked-in chat template rather than a hand-written format."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    if tools is not None:
        kwargs["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError as error:
        # ``enable_thinking`` is required by the released Qwen template.  Do
        # not silently substitute a generic template if it is unavailable.
        raise ValueError("tokenizer does not support the required native chat template") from error
    if not isinstance(rendered, str):
        raise ValueError("native chat template must render text")
    return rendered


def render_case_prompt(
    tokenizer: Any,
    case: dict[str, Any],
    fillers: list[Any],
    *,
    target_tokens: int | None = None,
) -> dict[str, Any]:
    """Render one native prompt and pad it with inert records to its bucket."""
    target = case["target_tokens"] if target_tokens is None else target_tokens
    if not isinstance(target, int) or not 1 <= target <= MAX_PROMPT_TOKENS:
        raise ValueError("target prompt tokens must be from 1 through 4,160")
    fillers = canonicalize_fillers(fillers)
    tools = case.get("tools") if case.get("track") == "tool_calling" else None
    started = time.monotonic()
    base_messages = list(case["messages"])
    records: list[str] = []
    for index in range(2048):
        messages = list(base_messages)
        if records:
            messages.insert(0, {"role": "system", "content": "Reference records only:\n" + "\n".join(records)})
        rendered = _apply_template(tokenizer, messages, tools)
        token_count = len(_token_ids(tokenizer, rendered))
        if token_count > MAX_PROMPT_TOKENS:
            raise ValueError("rendered prompt exceeds 4,160 tokens")
        if token_count >= target:
            if token_count > target + 64:
                raise ValueError("rendered prompt exceeds target bucket by more than 64 tokens")
            return {
                "rendered_prompt": rendered,
                "prompt_tokens": token_count,
                "rendered_prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
                "filler_records": len(records),
                "template_seconds": time.monotonic() - started,
                "messages": messages,
            }
        records.append(fillers[index % len(fillers)])
    raise ValueError("inert fillers could not reach target prompt tokens")


def parse_native_tool_call(tokenizer: Any, tools: list[dict[str, Any]], output: str) -> dict[str, Any]:
    """Require one exact Qwen envelope, then delegate inner parsing to MLX-LM."""
    if not callable(getattr(tokenizer, "tool_parser", None)):
        raise ValueError("tokenizer has no native tool parser")
    inner = extract_tool_envelope(output)
    call = tokenizer.tool_parser(inner, tools)
    if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
        raise ValueError("native tool parser returned an invalid call")
    return {"name": call["name"], "arguments": call["arguments"]}


def _score_response(case: dict[str, Any], output: str, parse_call: Callable[[str, list[dict[str, Any]]], dict[str, Any] | None]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Score the pre-tool generation and return an allowlisted parsed call."""
    if case["track"] == "structured_output":
        return score_structured(case, output), None
    if case["track"] == "instruction_faithfulness":
        return score_instruction(case, output), None

    call: dict[str, Any] | None = None
    parse_error: str | None = None
    if "<tool_call" in output:
        try:
            call = parse_call(output, case["tools"])
        except (TypeError, ValueError):
            parse_error = "tool_envelope"
    if case["must_call"]:
        score = score_tool(case, call, include_final=False)
        if parse_error:
            score["failure_codes"].append(parse_error)
        return score, call
    score = score_tool(case, call, output)
    if parse_error:
        score["failure_codes"].append(parse_error)
        score["strict_pass"] = False
    return score, call


def _tool_final_score(case: dict[str, Any], call: dict[str, Any], final_answer: str) -> dict[str, Any]:
    """Score a validated tool call and its sole grounded final generation."""
    return score_tool(case, call, final_answer)


def run_case_state_machine(
    case: dict[str, Any],
    *,
    prompt: str,
    generate: Callable[[str, int, str], dict[str, Any]],
    parse_call: Callable[[str, list[dict[str, Any]]], dict[str, Any] | None],
    render_tool_result: Callable[[str, dict[str, Any]], str],
    render_retry: Callable[[str, str], str] | None = None,
    initial_template_seconds: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Execute raw, at-most-one retry and (only then) mocked tool workflow.

    ``generate`` and ``render_tool_result`` are injected so this protocol has a
    complete non-model test seam.  No callable tool is accepted or invoked.
    """
    started = clock()
    attempts: list[dict[str, Any]] = []
    def set_template_time(attempt: dict[str, Any], seconds: float) -> None:
        attempt["template_seconds"] = seconds
        attempt["total_seconds"] = float(attempt.get("total_seconds", 0.0)) + seconds

    raw_attempt = generate(prompt, case["max_tokens"], "raw")
    set_template_time(raw_attempt, initial_template_seconds)
    raw_output = raw_attempt["output"]
    raw_score, raw_call = _score_response(case, raw_output, parse_call)
    attempts.append(raw_attempt)

    selected_output = raw_output
    selected_score = raw_score
    selected_call = raw_call
    retry_reason: str | None = None
    if not raw_score["strict_pass"]:
        retry_reason = build_retry_message(raw_score)
        retry_started = clock()
        retry_prompt = (
            render_retry(raw_output, retry_reason)
            if render_retry is not None
            else prompt + "\n\n" + retry_reason
        )
        retry_template_seconds = clock() - retry_started
        retry_attempt = generate(retry_prompt, case["max_tokens"], "retry")
        set_template_time(retry_attempt, retry_template_seconds)
        selected_output = retry_attempt["output"]
        selected_score, selected_call = _score_response(case, selected_output, parse_call)
        attempts.append(retry_attempt)

    # A mock result is disclosed only after the exact expected call validates.
    # It remains a plain checked-in value; there is no callable tool object.
    if (
        case["track"] == "tool_calling"
        and case["must_call"]
        and selected_call is not None
        and selected_score["call_pass"]
    ):
        final_started = clock()
        tool_prompt = render_tool_result(selected_output, selected_call)
        final_template_seconds = clock() - final_started
        final_attempt = generate(tool_prompt, case["max_tokens"], "final")
        set_template_time(final_attempt, final_template_seconds)
        final_answer = final_attempt["output"]
        selected_score = _tool_final_score(case, selected_call, final_answer)
        attempts.append(final_attempt)
        if raw_call is not None and retry_reason is None:
            raw_score = selected_score
        final_output: str | None = final_answer
    else:
        final_output = None

    return {
        "raw_output": raw_output,
        "raw_call": raw_call,
        "guarded_output": selected_output,
        "guarded_call": selected_call,
        "final_output": final_output,
        "raw_score": raw_score,
        "guarded_score": selected_score,
        "attempts": attempts,
        "attempt_count": len(attempts),
        "retry_count": 0 if retry_reason is None else 1,
        "retry_reason": retry_reason,
        "elapsed_seconds": clock() - started,
    }


def _finite_number(value: Any) -> float | int | None:
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def _generate_attempt(model: Any, tokenizer: Any, mx: Any, prompt: str, max_tokens: int, phase: str, *, stream_fn: Any = None, clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Generate greedily once and retain generation and MLX telemetry."""
    if stream_fn is None:
        from mlx_lm import stream_generate as stream_fn

    template_started = clock()
    # Prompt rendering and tokenisation are separated at the call site. This
    # timing remains useful for retry/final native templates.
    token_ids = _token_ids(tokenizer, prompt)
    tokenise_seconds = clock() - template_started
    before_active = int(mx.get_active_memory())
    before_cache = int(mx.get_cache_memory())
    mx.reset_peak_memory()
    started = clock()
    first_at: float | None = None
    output_parts: list[str] = []
    last: Any = None
    for response in stream_fn(model, tokenizer, prompt=token_ids, max_tokens=max_tokens, sampler=None):
        if first_at is None:
            first_at = clock()
        output_parts.append(response.text)
        last = response
    mx.synchronize()
    finished = clock()
    after_active = int(mx.get_active_memory())
    after_cache = int(mx.get_cache_memory())
    peak = int(mx.get_peak_memory())
    output = "".join(output_parts)
    generated = int(getattr(last, "generation_tokens", 0) or 0)
    inference_seconds = finished - started
    ttft_seconds = None if first_at is None else first_at - started
    decode_seconds = None if first_at is None else finished - first_at
    record: dict[str, Any] = {
        "phase": phase,
        "output": output,
        "template_seconds": 0.0,
        "tokenize_seconds": tokenise_seconds,
        "prompt_tokens": int(getattr(last, "prompt_tokens", len(token_ids))),
        "generated_tokens": generated,
        "total_tokens": len(token_ids) + generated,
        "ttft_seconds": ttft_seconds,
        "prompt_to_first_token_seconds": None if last is None or not _finite_number(getattr(last, "prompt_tps", None)) or not getattr(last, "prompt_tps") else len(token_ids) / float(last.prompt_tps),
        "prompt_tps": _finite_number(getattr(last, "prompt_tps", None)),
        "generation_tps": _finite_number(getattr(last, "generation_tps", None)),
        "decode_seconds": decode_seconds,
        "decode_tps": None if decode_seconds is None or decode_seconds <= 0 or generated <= 1 else (generated - 1) / decode_seconds,
        "inference_seconds": inference_seconds,
        "total_seconds": tokenise_seconds + inference_seconds,
        "finish_reason": getattr(last, "finish_reason", None),
        "output_characters": len(output),
        "mlx_active_before_bytes": before_active,
        "mlx_cache_before_bytes": before_cache,
        "mlx_peak_bytes": peak,
        "mlx_active_after_bytes": after_active,
        "mlx_cache_after_bytes": after_cache,
    }
    if not all(value is None or not isinstance(value, float) or math.isfinite(value) for value in record.values()):
        raise RuntimeError("generation telemetry contained a non-finite value")
    return record


def _render_tool_result(tokenizer: Any, case: dict[str, Any], base_messages: list[dict[str, str]], assistant_output: str, call: dict[str, Any]) -> str:
    """Render the native tool-result turn from only a checked-in mock value."""
    if call != case["expected_call"]:
        raise ValueError("cannot render an unchecked tool result")
    messages = list(base_messages)
    messages.append({"role": "assistant", "content": assistant_output})
    messages.append({"role": "tool", "name": call["name"], "content": json.dumps(case["mock_result"], ensure_ascii=False, allow_nan=False)})
    return _apply_template(tokenizer, messages, case["tools"])


def _render_retry(tokenizer: Any, case: dict[str, Any], base_messages: list[dict[str, str]], assistant_output: str, feedback: str) -> str:
    """Put corrective feedback in a native conversation, never in the gold data."""
    messages = list(base_messages)
    messages.append({"role": "assistant", "content": assistant_output})
    messages.append({"role": "user", "content": feedback})
    tools = case.get("tools") if case["track"] == "tool_calling" else None
    return _apply_template(tokenizer, messages, tools)


def _warmup(model: Any, tokenizer: Any, mx: Any) -> dict[str, float | int]:
    prompt = _apply_template(tokenizer, [{"role": "user", "content": "Reply with OK."}], None)
    started = time.monotonic()
    _generate_attempt(model, tokenizer, mx, prompt, 1, "warmup")
    mx.clear_cache()
    return {"seconds": time.monotonic() - started, "max_tokens": 1}


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    """Load once, warm once, then run the frozen bundle serially."""
    import mlx.core as mx
    from mlx_lm import load

    if args.max_tokens != MAX_TOKENS or args.max_retries != MAX_RETRIES:
        raise ValueError("worker requires 256 output tokens and exactly one retry")
    if args.memory_limit_gib != MAX_MEMORY_LIMIT_GIB:
        raise ValueError("worker requires the fixed 10 GiB MLX memory guideline")
    cases = load_cases(args.cases)
    validate_case_bundle(cases, expected_count=MAX_CASES)
    fillers = json.loads(args.fillers.read_text(encoding="utf-8"))
    canonicalize_fillers(fillers)
    if sha256_file(args.cases) != args.case_hash or sha256_file(args.fillers) != args.filler_hash:
        raise ValueError("source input hash mismatch")

    mx.set_memory_limit(args.memory_limit_gib * GIB)
    loaded_at = time.monotonic()
    model, tokenizer = load(str(args.model))
    load_seconds = time.monotonic() - loaded_at
    warmup = _warmup(model, tokenizer, mx)
    results: list[dict[str, Any]] = []
    for case in cases:
        rendered = render_case_prompt(tokenizer, case, fillers)

        def generate(prompt: str, max_tokens: int, phase: str) -> dict[str, Any]:
            return _generate_attempt(model, tokenizer, mx, prompt, max_tokens, phase)

        state = run_case_state_machine(
            case,
            prompt=rendered["rendered_prompt"],
            generate=generate,
            parse_call=lambda output, tools: parse_native_tool_call(tokenizer, tools, output),
            render_tool_result=lambda assistant_output, call: _render_tool_result(tokenizer, case, rendered["messages"], assistant_output, call),
            render_retry=lambda assistant_output, feedback: _render_retry(tokenizer, case, rendered["messages"], assistant_output, feedback),
            initial_template_seconds=rendered["template_seconds"],
        )
        results.append({
            "id": case["id"], "track": case["track"], "target_tokens": case["target_tokens"],
            "render": {key: value for key, value in rendered.items() if key not in ("rendered_prompt", "messages")},
            **state,
        })
        mx.clear_cache()
    return {
        "schema_version": 1,
        "settings": {"max_cases": MAX_CASES, "max_tokens": MAX_TOKENS, "max_retries": MAX_RETRIES, "memory_limit_gib": MAX_MEMORY_LIMIT_GIB, "batch_size": 1, "sampling": "greedy", "warmup_runs": 1},
        "case_bundle_sha256": args.case_hash,
        "filler_bundle_sha256": args.filler_hash,
        "source_hashes": {"tool_eval_worker.py": sha256_file(Path(__file__)), "tool_eval_lib.py": sha256_file(Path(__file__).with_name("tool_eval_lib.py"))},
        "evaluator_commit": args.evaluator_commit,
        "model_load_seconds": load_seconds,
        "warmup": warmup,
        "cases": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the serial MLX structured-output evaluation worker")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--fillers", type=Path, required=True)
    parser.add_argument("--case-hash", required=True)
    parser.add_argument("--filler-hash", required=True)
    parser.add_argument("--evaluator-commit", required=True)
    parser.add_argument("--memory-limit-gib", type=int, default=MAX_MEMORY_LIMIT_GIB)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        payload = run_worker(args)
        print("TOOL_EVAL_JSON=" + json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
