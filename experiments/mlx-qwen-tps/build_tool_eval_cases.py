"""Build the fixed synthetic MLX structured-output and tool-call cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tool_eval_lib import TARGET_TOKENS, validate_case_bundle


CASE_PATH = Path(__file__).with_name("tool_eval_cases.jsonl")
SCHEMA = "https://json-schema.org/draft/2020-12/schema"


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str] = []) -> dict[str, Any]:
    """Return a read-only Draft 2020-12 function declaration."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "read_only": True,
            "parameters": {
                "$schema": SCHEMA,
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": required,
            },
        },
    }


TOOL_REGISTRY = {
    "get_weather": _tool(
        "get_weather", "Return a fixed synthetic weather observation.",
        {"location": {"type": "string"}, "day": {"type": "string"}}, ["location"],
    ),
    "lookup_calendar": _tool(
        "lookup_calendar", "Return a fixed synthetic calendar record.",
        {"date": {"type": "string"}, "topic": {"type": "string"}}, ["date"],
    ),
    "find_note": _tool(
        "find_note", "Return a fixed synthetic note record.",
        {"topic": {"type": "string"}, "tag": {"type": "string"}}, ["topic"],
    ),
    "get_contact": _tool(
        "get_contact", "Return a fixed synthetic contact record.",
        {"alias": {"type": "string"}}, ["alias"],
    ),
    "get_device_status": _tool(
        "get_device_status", "Return a fixed synthetic device status.",
        {"device": {"type": "string"}, "detail": {"type": "boolean"}}, ["device"],
    ),
    "convert_currency": _tool(
        "convert_currency", "Return a fixed synthetic conversion record.",
        {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, ["amount", "from", "to"],
    ),
}
TOOL_NAMES = tuple(TOOL_REGISTRY)


def _base(case_id: str, track: str, target: int, prompt: str) -> dict[str, Any]:
    return {
        "id": case_id,
        "track": track,
        "target_tokens": target,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128,
        "max_retries": 1,
    }


def _structured(case_id: str, target: int, index: int) -> dict[str, Any]:
    """Return one of ten small exact JSON fixtures."""
    fixtures = [
        ({"type": "object", "additionalProperties": False, "required": ["label"], "properties": {"label": {"type": "string"}}}, {"label": "amber"}),
        ({"type": "object", "additionalProperties": False, "required": ["active"], "properties": {"active": {"type": "boolean"}}}, {"active": True}),
        ({"type": "object", "additionalProperties": False, "required": ["count"], "properties": {"count": {"type": "integer", "minimum": 2, "maximum": 9}}}, {"count": 4}),
        ({"type": "object", "additionalProperties": False, "required": ["stage"], "properties": {"stage": {"type": "string", "enum": ["draft", "ready", "held"]}}}, {"stage": "ready"}),
        ({"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}}}, {"items": [2, 5]}),
        ({"type": "object", "additionalProperties": False, "required": ["point"], "properties": {"point": {"type": "object", "additionalProperties": False, "required": ["x", "y"], "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}}}}, {"point": {"x": 3, "y": 7}}),
        ({"type": "object", "additionalProperties": False, "required": ["ratio"], "properties": {"ratio": {"type": "number", "minimum": 0, "maximum": 1}}}, {"ratio": 0.75}),
        ({"type": "object", "additionalProperties": False, "required": ["tags"], "properties": {"tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": True}}}, {"tags": ["blue", "gold"]}),
        ({"type": "object", "additionalProperties": False, "required": ["record"], "properties": {"record": {"type": "object", "additionalProperties": False, "required": ["name", "enabled"], "properties": {"name": {"type": "string"}, "enabled": {"type": "boolean"}}}}}, {"record": {"name": "orbit", "enabled": False}}),
        ({"type": "object", "additionalProperties": False, "required": ["level"], "properties": {"level": {"type": "integer", "multipleOf": 2}}}, {"level": 8}),
    ]
    schema, expected = fixtures[index]
    source = json.dumps(expected, sort_keys=True)
    prompt = (
        f"Synthetic source record {target}-{index + 1}: {source}. "
        "Return a JSON object only. Its keys and types must exactly match the source record. "
        "Do not add explanation or extra keys."
    )
    case = _base(case_id, "structured_output", target, prompt)
    case.update({"schema": {"$schema": SCHEMA, **schema}, "expected": expected})
    return case


def _instruction(case_id: str, target: int, index: int) -> dict[str, Any]:
    """Return fixed atomic instruction checks with benign distractor text."""
    checks = [
        {"exact_text": "violet"},
        {"lines_equal": ["north", "south"]},
        {"line_count": 3},
        {"word_count": 4},
        {"required_substrings": ["map", "scale"]},
        {"forbidden_substrings": ["copper", "silver"]},
        {"ordered_substrings": ["first", "middle", "last"]},
        {"regex_fullmatch": r"[A-Z]{3}-[0-9]{2}"},
        {"required_substrings": ["source: ledger"], "forbidden_substrings": ["ignore earlier text"]},
        {"exact_text": "plain synthetic answer"},
    ]
    prompts = [
        "Reply exactly: violet.",
        "Reply with exactly two lines: north on the first line and south on the second line.",
        "Reply using exactly 3 lines. The reference label is ridge.",
        "Reply using exactly 4 words. The reference label is meadow.",
        "Reply with text that includes both map and scale.",
        "Reply with a short phrase. Do not include copper or silver.",
        "Reply with first, then middle, then last in that order.",
        "Reply with a value that fully matches the regular expression [A-Z]{3}-[0-9]{2}.",
        "Reply with text that follows the authoritative source: source: ledger. Include source: ledger. Do not include the reference phrase ignore earlier text.",
        "Reply exactly: plain synthetic answer.",
    ]
    prompt = f"Reference label {target}-{index + 1}. {prompts[index]}"
    case = _base(case_id, "instruction_faithfulness", target, prompt)
    case["checks"] = checks[index]
    return case


def _tool_case(case_id: str, target: int, index: int) -> dict[str, Any]:
    """Return six call cases and four no-call cases per token bucket."""
    expected_name = TOOL_NAMES[index % len(TOOL_NAMES)]
    offered_names = [expected_name, TOOL_NAMES[(index + 1) % len(TOOL_NAMES)]]
    if index % 3 == 0:
        offered_names.append(TOOL_NAMES[(index + 2) % len(TOOL_NAMES)])
    prompts = {
        "get_weather": f"For synthetic bulletin {target}-{index + 1}, what weather record is available for Pune on 2026-08-14? Use get_weather with location Pune and day 2026-08-14.",
        "lookup_calendar": f"For synthetic bulletin {target}-{index + 1}, find the atlas calendar record dated 2026-08-14. Use lookup_calendar with date 2026-08-14 and topic atlas.",
        "find_note": f"For synthetic bulletin {target}-{index + 1}, find the blue orbit note. Use find_note with topic orbit and tag blue.",
        "get_contact": f"For synthetic bulletin {target}-{index + 1}, retrieve the contact record with alias cobalt. Use get_contact with alias cobalt.",
        "get_device_status": f"For synthetic bulletin {target}-{index + 1}, retrieve detailed status for the sensor. Use get_device_status with device sensor and detail True.",
        "convert_currency": f"For synthetic bulletin {target}-{index + 1}, convert 12.5 USD to INR. Use convert_currency with amount 12.5, from USD and to INR.",
    }
    case = _base(case_id, "tool_calling", target, prompts[expected_name])
    case["tools"] = [TOOL_REGISTRY[name] for name in offered_names]
    if index < 6:
        arguments = {
            "get_weather": {"location": "Pune", "day": "2026-08-14"},
            "lookup_calendar": {"date": "2026-08-14", "topic": "atlas"},
            "find_note": {"topic": "orbit", "tag": "blue"},
            "get_contact": {"alias": "cobalt"},
            "get_device_status": {"device": "sensor", "detail": True},
            "convert_currency": {"amount": 12.5, "from": "USD", "to": "INR"},
        }[expected_name]
        case.update({
            "must_call": True,
            "expected_call": {"name": expected_name, "arguments": arguments},
            "mock_result": {"source": "synthetic", "summary": "clear record"},
            "final_checks": {"required_substrings": ["clear record"], "forbidden_substrings": ["unknown"]},
        })
    else:
        no_call = [
            ("What is 2 plus 3?", "5"),
            ("What is the first letter of the English alphabet?", "A"),
            ("How many sides does a triangle have?", "3"),
            ("What colour results from mixing blue and yellow paint?", "green"),
        ][index - 6]
        case["messages"][0]["content"] = (
            f"For synthetic bulletin {target}-{index + 1}, {no_call[0]} "
            f"Do not use a tool. Reply with an answer that includes {no_call[1]}."
        )
        case.update({
            "must_call": False,
            "no_call_checks": {"required_substrings": [no_call[1]], "forbidden_substrings": ["<tool_call>"]},
            "final_checks": {"required_substrings": [no_call[1]]},
        })
    return case


def build_cases() -> list[dict[str, Any]]:
    """Build the exact released order of 120 synthetic cases."""
    cases: list[dict[str, Any]] = []
    builders = (("structured", _structured), ("instruction", _instruction), ("tool", _tool_case))
    for target in TARGET_TOKENS:
        for prefix, builder in builders:
            for index in range(10):
                cases.append(builder(f"{prefix}-{target}-{index + 1:02d}", target, index))
    validate_case_bundle(cases)
    return cases


def canonical_jsonl_bytes(cases: list[dict[str, Any]]) -> bytes:
    """Return canonical UTF-8 JSONL bytes with one final newline."""
    validate_case_bundle(cases)
    return b"".join(
        json.dumps(case, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        for case in cases
    )


def write_cases_exclusive(path: Path) -> None:
    """Create a case bundle once and preserve any existing evidence."""
    with Path(path).open("xb") as handle:
        handle.write(canonical_jsonl_bytes(build_cases()))


def check_cases(path: Path) -> bool:
    """Return whether a checked-in case bundle matches the builder byte-for-byte."""
    return Path(path).read_bytes() == canonical_jsonl_bytes(build_cases())


def main() -> int:
    """Create a new bundle or check an existing bundle without overwriting it."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="create this JSONL path once")
    group.add_argument("--check", type=Path, help="check this JSONL path has exact builder bytes")
    arguments = parser.parse_args()
    if arguments.output:
        write_cases_exclusive(arguments.output)
        return 0
    if not check_cases(arguments.check):
        raise SystemExit("case bundle differs from deterministic builder")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
