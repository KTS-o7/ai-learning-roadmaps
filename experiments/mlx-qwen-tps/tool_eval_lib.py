"""Pure validation and scoring for the MLX tool evaluation.

The module has no MLX imports. It accepts only finite JSON-compatible data so
the worker and parent process can keep their evidence deterministic.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


TRACKS = ("structured_output", "instruction_faithfulness", "tool_calling")
TARGET_TOKENS = (512, 1024, 2048, 4096)
_UNSAFE_DESCRIPTION = re.compile(
    r"\b(network|shell|write|delete|mutat(?:e|ion|ing))\b", re.IGNORECASE
)
_CHECK_VALUE_TYPES = {
    "exact_text": str,
    "lines_equal": list,
    "line_count": int,
    "word_count": int,
    "required_substrings": list,
    "forbidden_substrings": list,
    "ordered_substrings": list,
    "regex_fullmatch": str,
}


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"JSON value {value!r} is not allowed")


def strict_json_loads(text: str) -> Any:
    """Parse one complete JSON value and reject non-finite constants."""
    try:
        return json.loads(text.strip(), parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError("output is not complete valid JSON") from error


def _require_json(value: Any, *, label: str) -> None:
    try:
        json.dumps(value, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be JSON-compatible and finite") from error


def _pointer(error: Any) -> str:
    return "/" + "/".join(str(part) for part in error.absolute_path) if error.absolute_path else "/"


def _schema_errors(schema: dict[str, Any], value: Any) -> list[Any]:
    try:
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
    except Exception as error:  # jsonschema gives several public error types
        raise ValueError("invalid Draft 2020-12 schema") from error
    return sorted(validator.iter_errors(value), key=lambda error: list(error.absolute_path))


def _validate_instruction_checks(checks: Any, *, label: str) -> None:
    """Require non-empty, typed deterministic text checks."""
    if not isinstance(checks, dict) or not checks:
        raise ValueError(f"{label} cannot be empty")
    for name, value in checks.items():
        expected_type = _CHECK_VALUE_TYPES.get(name)
        if expected_type is None:
            raise ValueError(f"unknown instruction check: {name}")
        if not isinstance(value, expected_type) or (expected_type is int and isinstance(value, bool)):
            raise ValueError(f"{label} {name} has an invalid type")
        if name in ("line_count", "word_count") and value < 0:
            raise ValueError(f"{label} {name} cannot be negative")
        if name in ("lines_equal", "required_substrings", "forbidden_substrings", "ordered_substrings"):
            if not value or not all(isinstance(item, str) for item in value):
                raise ValueError(f"{label} {name} must be a non-empty list of strings")
        if name == "regex_fullmatch":
            try:
                re.compile(value)
            except re.error as error:
                raise ValueError(f"{label} regex_fullmatch is invalid") from error


def _typed_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON values without treating equal-looking types as equal."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _typed_equal(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _typed_equal(item, expected[index]) for index, item in enumerate(actual)
        )
    return actual == expected


def _tool_function(tool: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(tool, dict) or tool.get("type") != "function":
        raise ValueError("tool must have type 'function'")
    function = tool.get("function")
    if not isinstance(function, dict):
        raise ValueError("tool function is required")
    return function


def _validate_tool(tool: dict[str, Any]) -> str:
    function = _tool_function(tool)
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool name is required")
    if function.get("read_only") is not True:
        raise ValueError("tool read_only must be true")
    parameters = function.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("tool parameters are required")
    if parameters.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        raise ValueError("tool parameters must use Draft 2020-12")
    _schema_errors(parameters, {})

    def descriptions(value: Any) -> list[str]:
        found: list[str] = []
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "description" and isinstance(item, str):
                    found.append(item)
                found.extend(descriptions(item))
        elif isinstance(value, list):
            for item in value:
                found.extend(descriptions(item))
        return found

    if any(_UNSAFE_DESCRIPTION.search(item) for item in descriptions(function)):
        raise ValueError("tool description enables an unsafe capability")
    return name


def validate_case_bundle(cases: list[dict[str, Any]], *, expected_count: int = 120) -> None:
    """Require the released case distribution and safe deterministic contract."""
    if not isinstance(cases, list) or len(cases) != expected_count:
        raise ValueError(f"bundle must contain exactly {expected_count} cases")
    identifiers: set[str] = set()
    counts: Counter[str] = Counter()
    buckets: Counter[int] = Counter()
    cross_counts: Counter[tuple[str, int]] = Counter()
    tool_call_counts: Counter[bool] = Counter()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("case must be an object")
        _require_json(case, label="case")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("case id is required")
        if case_id in identifiers:
            raise ValueError(f"duplicate case id: {case_id}")
        identifiers.add(case_id)
        track = case.get("track")
        if track not in TRACKS:
            raise ValueError("case track is not recognised")
        target = case.get("target_tokens")
        if target not in TARGET_TOKENS:
            raise ValueError("case target_tokens is not recognised")
        messages = case.get("messages")
        if not isinstance(messages, list) or len(messages) != 1:
            raise ValueError("case requires exactly one user message")
        message = messages[0]
        if not isinstance(message, dict) or message.get("role") != "user" or not isinstance(message.get("content"), str):
            raise ValueError("case requires exactly one user message")
        max_tokens = case.get("max_tokens")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 256:
            raise ValueError("max_tokens must be from 1 to 256")
        if case.get("max_retries") != 1:
            raise ValueError("max_retries must equal 1")
        if track == "structured_output":
            if not isinstance(case.get("schema"), dict) or "expected" not in case:
                raise ValueError("structured case requires schema and expected value")
            if case["schema"].get("$schema") != "https://json-schema.org/draft/2020-12/schema":
                raise ValueError("structured schema must use Draft 2020-12")
            expected_errors = _schema_errors(case["schema"], case["expected"])
            if expected_errors:
                raise ValueError("structured expected value does not satisfy schema")
        elif track == "instruction_faithfulness":
            _validate_instruction_checks(case.get("checks"), label="checks")
        else:
            tools = case.get("tools")
            if not isinstance(tools, list) or len(tools) not in (2, 3):
                raise ValueError("tool case requires 2 or 3 tools")
            names = [_validate_tool(tool) for tool in tools]
            if len(set(names)) != len(names):
                raise ValueError("tool names must be unique")
            if not isinstance(case.get("must_call"), bool):
                raise ValueError("tool case must state must_call")
            if case["must_call"]:
                expected_call = case.get("expected_call")
                if not isinstance(expected_call, dict) or expected_call.get("name") not in names or not isinstance(expected_call.get("arguments"), dict):
                    raise ValueError("must-call case requires an offered expected_call")
                expected_function = _offered_tools(case)[expected_call["name"]]
                if _schema_errors(expected_function["parameters"], expected_call["arguments"]):
                    raise ValueError("expected tool arguments do not satisfy offered schema")
            else:
                _validate_instruction_checks(case.get("no_call_checks"), label="no_call_checks")
            _validate_instruction_checks(case.get("final_checks"), label="final_checks")
            tool_call_counts[case["must_call"]] += 1
        counts[track] += 1
        buckets[target] += 1
        cross_counts[(track, target)] += 1
    if counts != Counter({track: 40 for track in TRACKS}):
        raise ValueError("each track must contain 40 cases")
    if buckets != Counter({target: 30 for target in TARGET_TOKENS}):
        raise ValueError("each target_tokens bucket must contain 30 cases")
    if any(cross_counts[(track, target)] != 10 for track in TRACKS for target in TARGET_TOKENS):
        raise ValueError("each track and target_tokens bucket must contain 10 cases")
    if tool_call_counts != Counter({True: 24, False: 16}):
        raise ValueError("tool cases must contain exactly 24 must-call and 16 no-call cases")


def score_structured(case: dict[str, Any], output: str) -> dict[str, Any]:
    """Score a complete JSON response against its schema and exact value."""
    result: dict[str, Any] = {
        "parse_pass": False,
        "schema_pass": False,
        "semantic_pass": False,
        "strict_pass": False,
        "failure_codes": [],
        "pointers": [],
    }
    try:
        parsed = strict_json_loads(output)
    except ValueError:
        result["failure_codes"].append("json_parse")
        return result
    result["parse_pass"] = True
    errors = _schema_errors(case["schema"], parsed)
    if errors:
        result["failure_codes"].append("json_schema")
        result["pointers"] = [_pointer(error) for error in errors]
        return result
    result["schema_pass"] = True
    if not _typed_equal(parsed, case["expected"]):
        result["failure_codes"].append("semantic_mismatch")
        return result
    result["semantic_pass"] = True
    result["strict_pass"] = True
    return result


def score_instruction(case_or_checks: dict[str, Any], output: str) -> dict[str, Any]:
    """Score explicit text constraints without normalising the response."""
    checks = case_or_checks.get("checks", case_or_checks)
    _validate_instruction_checks(checks, label="checks")
    lines = output.splitlines()
    words = output.split()
    results: dict[str, bool] = {}
    for name, expected in checks.items():
        if name == "exact_text":
            value = output == expected
        elif name == "lines_equal":
            value = lines == expected
        elif name == "line_count":
            value = len(lines) == expected
        elif name == "word_count":
            value = len(words) == expected
        elif name == "required_substrings":
            value = all(item in output for item in expected)
        elif name == "forbidden_substrings":
            value = all(item not in output for item in expected)
        elif name == "ordered_substrings":
            position = 0
            value = True
            for item in expected:
                found = output.find(item, position)
                if found < 0:
                    value = False
                    break
                position = found + len(item)
        elif name == "regex_fullmatch":
            value = re.fullmatch(expected, output) is not None
        else:
            raise ValueError(f"unknown instruction check: {name}")
        results[name] = value
    failed = [name for name, value in results.items() if not value]
    return {
        "checks": results,
        "passed": len(results) - len(failed),
        "total": len(results),
        "strict_pass": not failed,
        "failure_codes": failed,
        "pointers": [],
    }


def _offered_tools(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {_tool_function(tool)["name"]: _tool_function(tool) for tool in case["tools"]}


def score_tool(
    case: dict[str, Any],
    call: dict[str, Any] | None,
    final_answer: str | None = None,
    *,
    include_final: bool = True,
) -> dict[str, Any]:
    """Score a parsed call or no-call decision and its optional final answer.

    The worker uses ``include_final=False`` only while deciding whether a
    must-call response is safe to expose to its checked-in mock result.  The
    final answer is then scored in a separate native tool-result turn.
    """
    result: dict[str, Any] = {
        "call_pass": False,
        "tool_name_pass": False,
        "schema_pass": False,
        "arguments_pass": False,
        "argument_fields": {"passed": 0, "total": 0},
        "no_call_pass": True,
        "final_pass": True,
        "strict_pass": False,
        "failure_codes": [],
        "pointers": [],
    }
    final_checks = case.get("final_checks")
    if not isinstance(final_checks, dict) or not final_checks:
        result["final_pass"] = False
        result["failure_codes"].append("missing_final_checks")
    must_call = case["must_call"]
    if not must_call:
        if call is not None:
            result["failure_codes"].append("unexpected_tool_call")
        else:
            result["call_pass"] = True
            no_call = score_instruction(case.get("no_call_checks", {}), final_answer or "")
            result["no_call_pass"] = no_call["strict_pass"]
            if not result["no_call_pass"]:
                result["failure_codes"].extend(no_call["failure_codes"])
        result["strict_pass"] = result["call_pass"] and result["no_call_pass"] and result["final_pass"]
        return result
    if call is None:
        result["failure_codes"].append("missing_tool_call")
        return result
    if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
        result["failure_codes"].append("malformed_tool_call")
        return result
    offered = _offered_tools(case)
    name = call["name"]
    if name not in offered:
        result["failure_codes"].append("tool_not_offered")
        return result
    expected = case["expected_call"]
    if name != expected["name"]:
        result["failure_codes"].append("wrong_tool")
        return result
    result["tool_name_pass"] = True
    expected_args = expected["arguments"]
    result["argument_fields"] = {
        "passed": sum(
            field in call["arguments"]
            and type(call["arguments"][field]) is type(value)
            and call["arguments"][field] == value
            for field, value in expected_args.items()
        ),
        "total": len(expected_args),
    }
    errors = _schema_errors(offered[name]["parameters"], call["arguments"])
    if errors:
        result["failure_codes"].append("json_schema")
        result["pointers"] = [_pointer(error) for error in errors]
        return result
    result["schema_pass"] = True
    if not _typed_equal(call["arguments"], expected_args):
        result["failure_codes"].append("arguments_mismatch")
        return result
    result["arguments_pass"] = True
    result["call_pass"] = True
    if include_final and result["final_pass"]:
        final = score_instruction(final_checks, final_answer or "")
        result["final_pass"] = final["strict_pass"]
        if not result["final_pass"]:
            result["failure_codes"].extend(final["failure_codes"])
    result["strict_pass"] = result["call_pass"] and result["final_pass"]
    return result


def build_retry_message(score: dict[str, Any]) -> str:
    """Describe failures for one retry without revealing any expected value."""
    codes = score.get("failure_codes", [])
    pointers = score.get("pointers", [])
    details = ", ".join([*map(str, codes), *map(str, pointers)]) or "validation failed"
    return f"Your previous response failed deterministic validation: {details}. Return a replacement response only."


def wilson_interval(passed: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided 95% Wilson interval for a binary rate."""
    if type(passed) is not int or type(total) is not int or type(z) not in (int, float) or not math.isfinite(z) or z <= 0 or not 0 <= passed <= total or total == 0:
        raise ValueError("passed and total must define a non-empty count")
    proportion = passed / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((proportion * (1 - proportion) + z * z / (4 * total)) / total) / denominator
    return centre - margin, centre + margin


def _percentile(values: list[float], percentile: float) -> float:
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile / 100
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def describe(values: list[float]) -> dict[str, float]:
    """Return fixed descriptive statistics for finite numeric values."""
    if not values or not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise ValueError("values must be a non-empty finite numeric sequence")
    numeric = [float(value) for value in values]
    return {
        "count": len(numeric),
        "mean": statistics.mean(numeric),
        "median": statistics.median(numeric),
        "stdev": statistics.stdev(numeric) if len(numeric) > 1 else 0.0,
        "min": min(numeric),
        "max": max(numeric),
        "p50": _percentile(numeric, 50),
        "p90": _percentile(numeric, 90),
        "p95": _percentile(numeric, 95),
        "p99": _percentile(numeric, 99),
    }


def _pass_summary(cases: list[dict[str, Any]], key: str) -> dict[str, Any]:
    passed = sum(bool(case.get(key, {}).get("strict_pass")) for case in cases)
    total = len(cases)
    low, high = wilson_interval(passed, total)
    return {"passed": passed, "total": total, "percent": passed * 100 / total, "wilson_95": [low, high]}


def _rate(passed: int, total: int) -> dict[str, Any]:
    low, high = wilson_interval(passed, total)
    return {
        "passed": passed,
        "total": total,
        "percent": passed * 100 / total,
        "wilson_95": [low, high],
    }


def _score_metric_summary(cases: list[dict[str, Any]], score_name: str) -> dict[str, Any]:
    """Summarise deterministic booleans and atomic instruction/tool checks."""
    totals: Counter[str] = Counter()
    passed: Counter[str] = Counter()
    argument_passed = 0
    argument_total = 0
    for case in cases:
        score = case[score_name]
        for key, value in score.items():
            if type(value) is bool:
                totals[key] += 1
                passed[key] += int(value)
        checks = score.get("checks")
        if isinstance(checks, dict):
            for name, value in checks.items():
                if type(value) is bool:
                    totals[f"instruction_{name}"] += 1
                    passed[f"instruction_{name}"] += int(value)
        fields = score.get("argument_fields")
        if isinstance(fields, dict) and type(fields.get("passed")) is int and type(fields.get("total")) is int:
            argument_passed += fields["passed"]
            argument_total += fields["total"]
    result = {name: _rate(passed[name], totals[name]) for name in sorted(totals)}
    if argument_total:
        result["tool_argument_fields"] = _rate(argument_passed, argument_total)
    return result


def _attempt_metric_summary(cases: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Describe every finite per-attempt runtime and MLX memory field."""
    values: defaultdict[str, list[float]] = defaultdict(list)
    for case in cases:
        attempts = case.get("attempts", [])
        if not isinstance(attempts, list):
            raise ValueError("evaluation attempts must be a list")
        for attempt in attempts:
            if not isinstance(attempt, dict):
                raise ValueError("evaluation attempt must be an object")
            for name, value in attempt.items():
                if type(value) in (int, float) and math.isfinite(value):
                    values[name].append(float(value))
                elif value is not None and name.endswith(("_seconds", "_tps", "_tokens", "_bytes", "_characters")):
                    raise ValueError(f"attempt metric {name!r} must be finite numeric or null")
    return {name: describe(metric_values) for name, metric_values in sorted(values.items())}


def summarize_evaluation(payload: dict[str, Any]) -> dict[str, Any]:
    """Summarise raw and guarded strict scores without changing case evidence."""
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError("payload requires schema_version 1")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("payload requires non-empty cases")
    identifiers: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("evaluation case must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in identifiers:
            raise ValueError("evaluation case requires a unique id")
        identifiers.add(case_id)
        if case.get("track") not in TRACKS:
            raise ValueError("evaluation case track is not recognised")
        for score_name in ("raw_score", "guarded_score"):
            score = case.get(score_name)
            if not isinstance(score, dict) or type(score.get("strict_pass")) is not bool:
                raise ValueError(f"evaluation {score_name} requires boolean strict_pass")
        if "elapsed_seconds" in case and (type(case["elapsed_seconds"]) not in (int, float) or not math.isfinite(case["elapsed_seconds"])):
            raise ValueError("elapsed_seconds must be finite numeric")
    result: dict[str, Any] = {"overall": {}, "by_track": {}, "by_target_tokens": {}, "attempt_metrics": {}}
    raw = _pass_summary(cases, "raw_score")
    guarded = _pass_summary(cases, "guarded_score")
    result["overall"] = {
        "raw": raw,
        "guarded": guarded,
        "guard_uplift_percentage_points": guarded["percent"] - raw["percent"],
    }
    for track in sorted({case.get("track") for case in cases}):
        selected = [case for case in cases if case.get("track") == track]
        result["by_track"][track] = {
            "raw": _pass_summary(selected, "raw_score"),
            "guarded": _pass_summary(selected, "guarded_score"),
            "raw_metrics": _score_metric_summary(selected, "raw_score"),
            "guarded_metrics": _score_metric_summary(selected, "guarded_score"),
        }
    targets = {case.get("target_tokens") for case in cases}
    if targets != {None}:
        if not all(type(target) is int and target in TARGET_TOKENS for target in targets):
            raise ValueError("evaluation target_tokens are not recognised")
        for target in sorted(targets):
            selected = [case for case in cases if case.get("target_tokens") == target]
            result["by_target_tokens"][str(target)] = {
                "raw": _pass_summary(selected, "raw_score"),
                "guarded": _pass_summary(selected, "guarded_score"),
            }
    result["attempt_metrics"] = _attempt_metric_summary(cases)
    elapsed = [case["elapsed_seconds"] for case in cases if isinstance(case.get("elapsed_seconds"), (int, float))]
    if elapsed:
        result["elapsed_seconds"] = describe(elapsed)
    return result


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file's exact bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Load JSONL cases and reject blank lines, malformed JSON and NaN."""
    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            raise ValueError(f"blank JSONL line {line_number}")
        item = strict_json_loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"JSONL line {line_number} is not an object")
        cases.append(item)
    return cases


def extract_tool_envelope(output: str) -> str:
    """Extract exactly one complete native tool-call envelope."""
    start = "<tool_call>"
    end = "</tool_call>"
    if (
        not isinstance(output, str)
        or output.count(start) != 1
        or output.count(end) != 1
        or not output.startswith(start)
        or not output.endswith(end)
    ):
        raise ValueError("response must contain exactly one tool-call envelope")
    inner = output[len(start) : -len(end)]
    if not inner:
        raise ValueError("tool-call envelope cannot be empty")
    return inner


def parse_tool_eval_payload(output: str) -> dict[str, Any]:
    """Read the one marked finite JSON payload emitted by the worker."""
    prefix = "TOOL_EVAL_JSON="
    matches = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError("worker must emit exactly one TOOL_EVAL_JSON marker")
    payload = strict_json_loads(matches[0])
    if not isinstance(payload, dict):
        raise ValueError("TOOL_EVAL_JSON payload must be an object")
    return payload
