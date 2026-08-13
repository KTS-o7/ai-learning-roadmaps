#!/usr/bin/env python3
"""Derive an immutable compact summary from one raw tool-evaluation record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bench import EXPERIMENT_DIR, safe_output_path
from benchlib import write_json_exclusive
from tool_eval import CASES_PATH, FILLERS_PATH, MAX_CASES, MODEL_REVISION, source_hashes
from tool_eval_lib import load_cases, sha256_file, strict_json_loads, summarize_evaluation, validate_case_bundle


def _read_json(path: Path) -> dict[str, Any]:
    payload = strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("raw evidence must be a JSON object")
    return payload


def validate_raw_evidence(payload: dict[str, Any]) -> None:
    """Prove raw evidence still agrees with frozen inputs and evaluator files."""
    cases = load_cases(CASES_PATH)
    validate_case_bundle(cases, expected_count=MAX_CASES)
    if payload.get("schema_version") != 1:
        raise ValueError("raw evidence schema version is not supported")
    if payload.get("model", {}).get("revision") != MODEL_REVISION:
        raise ValueError("raw evidence model revision does not match the fixed protocol")
    if payload.get("case_bundle_sha256") != sha256_file(CASES_PATH):
        raise ValueError("raw evidence case-bundle hash does not match current bundle")
    if payload.get("filler_bundle_sha256") != sha256_file(FILLERS_PATH):
        raise ValueError("raw evidence filler hash does not match current fillers")
    if payload.get("source_hashes") != source_hashes():
        raise ValueError("raw evidence evaluator source hashes do not match this checkout")
    output_cases = payload.get("cases")
    expected_ids = [case["id"] for case in cases]
    if not isinstance(output_cases, list) or [case.get("id") for case in output_cases if isinstance(case, dict)] != expected_ids:
        raise ValueError("raw evidence cases do not match the frozen bundle")


def build_summary(raw_path: Path) -> dict[str, Any]:
    raw = _read_json(raw_path)
    validate_raw_evidence(raw)
    summary = summarize_evaluation(raw)
    return {
        "schema_version": 1,
        "raw_path": str(raw_path.relative_to(EXPERIMENT_DIR.parents[1])),
        "raw_sha256": sha256_file(raw_path),
        "case_bundle_sha256": raw["case_bundle_sha256"],
        "filler_bundle_sha256": raw["filler_bundle_sha256"],
        "source_hashes": raw["source_hashes"],
        "model": raw["model"],
        "summary": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a hash-bound MLX tool-evaluation summary")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        raw_path = args.raw.resolve()
        if not raw_path.is_file():
            raise ValueError("raw evidence file does not exist")
        output_path = safe_output_path(args.output)
        if output_path.parent == (EXPERIMENT_DIR / "results" / "raw").resolve():
            raise ValueError("summary output must not be written under results/raw")
        write_json_exclusive(output_path, build_summary(raw_path))
        print(f"Saved {output_path.relative_to(EXPERIMENT_DIR.parents[1])}")
    except (FileExistsError, OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
