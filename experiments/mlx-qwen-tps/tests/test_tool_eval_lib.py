"""Tests for the deterministic structured-output and tool-call evaluator."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_DIR))

from tool_eval_lib import (  # noqa: E402
    build_retry_message,
    describe,
    extract_tool_envelope,
    load_cases,
    parse_tool_eval_payload,
    score_instruction,
    score_structured,
    score_tool,
    sha256_file,
    summarize_evaluation,
    validate_case_bundle,
    wilson_interval,
)
from benchlib import vm_stat_delta  # noqa: E402
from tool_eval_worker import (  # noqa: E402
    canonicalize_fillers,
    _generate_attempt,
    parse_native_tool_call,
    render_case_prompt,
    run_case_state_machine,
)
from tool_eval import (  # noqa: E402
    MAX_CASES as WORKER_CASES,
    MODEL_ID,
    MODEL_REVISION,
    public_command as tool_eval_public_command,
    resolve_evaluation_snapshot,
    source_hashes_at_commit,
    source_hashes as tool_eval_source_hashes,
    validate_evaluation_cases,
    validate_raw_payload,
    validate_worker_payload,
)
from analyze_tool_eval import build_summary  # noqa: E402


BUCKETS = (512, 1024, 2048, 4096)


class ToolEvalCliTests(unittest.TestCase):
    def test_cli_has_no_download_escape_hatch_and_resolver_is_offline(self):
        import tool_eval

        parser = tool_eval.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "run", "--label", "test", "--output", "experiments/mlx-qwen-tps/results/raw/test.json",
                "--allow-download",
            ])
        with mock.patch.object(tool_eval, "resolve_snapshot", return_value=(Path("/model"), MODEL_REVISION)) as resolve:
            self.assertEqual(
                resolve_evaluation_snapshot(MODEL_ID, MODEL_REVISION),
                (Path("/model"), MODEL_REVISION),
            )
        resolve.assert_called_once_with(MODEL_ID, MODEL_REVISION, allow_download=False)


class EvaluatorSourceEvidenceTests(unittest.TestCase):
    def test_source_hashes_at_commit_rejects_untrusted_commit_and_names(self):
        with self.assertRaisesRegex(ValueError, "40-character"):
            source_hashes_at_commit("not-a-commit", {"tool_eval.py": "a" * 64})
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            source_hashes_at_commit("0" * 40, {"unknown.py": "a" * 64})
        with self.assertRaisesRegex(ValueError, "unreachable"):
            source_hashes_at_commit("0" * 40, tool_eval_source_hashes())

    def test_source_hashes_at_commit_rejects_a_missing_allowlisted_blob(self):
        with mock.patch(
            "tool_eval.subprocess.run",
            side_effect=(
                subprocess.CompletedProcess(["git"], 0),
                subprocess.CompletedProcess(["git"], 0),
                subprocess.CalledProcessError(128, ["git", "show"]),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "missing tool_eval.py"):
                source_hashes_at_commit("a" * 40, tool_eval_source_hashes())

    def test_source_hashes_at_commit_rejects_a_reachable_non_ancestor(self):
        def git_run(command, **_kwargs):
            if command[1] == "cat-file":
                return subprocess.CompletedProcess(command, 0)
            if command[1] == "merge-base":
                return subprocess.CompletedProcess(command, 1)
            raise AssertionError("blob lookup must not follow an unapproved commit")

        with mock.patch("tool_eval.subprocess.run", side_effect=git_run):
            with self.assertRaisesRegex(ValueError, "not an ancestor"):
                source_hashes_at_commit("a" * 40, tool_eval_source_hashes())

    def test_measured_raw_rebuilds_the_same_summary_from_its_recorded_commit(self):
        raw_path = EXPERIMENT_DIR / "results" / "raw" / "tool-eval-qwen35-2b-q4.json"
        summary_path = EXPERIMENT_DIR / "results" / "2026-08-13-m3-pro-tool-eval-summary.json"
        if not raw_path.is_file() or not summary_path.is_file():
            self.skipTest("measured evidence is not available in this checkout")
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        self.assertEqual(
            source_hashes_at_commit(raw["evaluator_commit"], raw["source_hashes"]),
            raw["source_hashes"],
        )
        expected_bytes = summary_path.read_bytes()
        rebuilt = json.dumps(
            build_summary(raw_path), indent=2, sort_keys=True, ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8") + b"\n"
        self.assertEqual(rebuilt, expected_bytes)


def structured_case(case_id: str = "structured-001") -> dict:
    return {
        "id": case_id,
        "track": "structured_output",
        "target_tokens": 512,
        "messages": [{"role": "user", "content": "Return the status record."}],
        "max_tokens": 64,
        "max_retries": 1,
        "schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "count"],
            "properties": {
                "status": {"type": "string", "enum": ["ready", "waiting"]},
                "count": {"type": "integer", "minimum": 0},
            },
        },
        "expected": {"status": "ready", "count": 3},
    }


def instruction_case(case_id: str = "instruction-001") -> dict:
    return {
        "id": case_id,
        "track": "instruction_faithfulness",
        "target_tokens": 512,
        "messages": [{"role": "user", "content": "Follow the response checks."}],
        "max_tokens": 64,
        "max_retries": 1,
        "checks": {
            "exact_text": "North\nSouth",
            "lines_equal": ["North", "South"],
            "line_count": 2,
            "word_count": 2,
            "required_substrings": ["North", "South"],
            "forbidden_substrings": ["East"],
            "ordered_substrings": ["North", "South"],
            "regex_fullmatch": r"North\nSouth",
        },
    }


def tool_case(case_id: str = "tool-001", *, must_call: bool = True) -> dict:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Return the fixed synthetic weather record.",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["location"],
                    "properties": {"location": {"type": "string"}, "day": {"type": "string"}},
                },
                "read_only": True,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_device_status",
                "description": "Return the fixed synthetic device status.",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"device": {"type": "string"}},
                },
                "read_only": True,
            },
        },
    ]
    case = {
        "id": case_id,
        "track": "tool_calling",
        "target_tokens": 512,
        "messages": [{"role": "user", "content": "Use the offered synthetic tools only."}],
        "max_tokens": 64,
        "max_retries": 1,
        "tools": tools,
        "must_call": must_call,
        "no_call_checks": {"required_substrings": ["cannot look that up"]},
        "final_checks": {"required_substrings": ["clear"]},
    }
    if must_call:
        case["expected_call"] = {"name": "get_weather", "arguments": {"location": "Pune"}}
    return case


def valid_bundle() -> list[dict]:
    cases: list[dict] = []
    for track in ("structured_output", "instruction_faithfulness", "tool_calling"):
        for bucket in BUCKETS:
            for index in range(10):
                case_id = f"{track}-{bucket}-{index:02d}"
                if track == "structured_output":
                    case = structured_case(case_id)
                elif track == "instruction_faithfulness":
                    case = instruction_case(case_id)
                else:
                    case = tool_case(case_id, must_call=index < 6)
                case["target_tokens"] = bucket
                cases.append(case)
    return cases


class CaseValidationTests(unittest.TestCase):
    def test_accepts_exact_valid_bundle(self):
        validate_case_bundle(valid_bundle())

    def test_rejects_duplicate_and_invalid_case_contracts(self):
        cases = valid_bundle()
        variants = []
        duplicate = [*cases]
        duplicate[-1] = {**duplicate[-1], "id": duplicate[0]["id"]}
        variants.append((duplicate, "duplicate"))
        unknown = [*cases]
        unknown[0] = {**unknown[0], "track": "unknown"}
        variants.append((unknown, "track"))
        target = [*cases]
        target[0] = {**target[0], "target_tokens": 700}
        variants.append((target, "target"))
        retries = [*cases]
        retries[0] = {**retries[0], "max_retries": 2}
        variants.append((retries, "max_retries"))
        mutable = [*cases]
        mutable[-1] = json.loads(json.dumps(mutable[-1]))
        mutable[-1]["tools"][0]["function"]["read_only"] = False
        variants.append((mutable, "read_only"))
        missing_schema = [*cases]
        missing_schema[-1] = json.loads(json.dumps(missing_schema[-1]))
        del missing_schema[-1]["tools"][0]["function"]["parameters"]
        variants.append((missing_schema, "parameters"))
        invalid_schema = [*cases]
        invalid_schema[0] = json.loads(json.dumps(invalid_schema[0]))
        invalid_schema[0]["schema"]["type"] = "not-a-json-schema-type"
        variants.append((invalid_schema, "Draft 2020-12"))
        invalid_expected = [*cases]
        invalid_expected[0] = json.loads(json.dumps(invalid_expected[0]))
        invalid_expected[0]["expected"]["count"] = -1
        variants.append((invalid_expected, "expected value does not satisfy"))
        invalid_arguments = [*cases]
        tool_index = next(index for index, case in enumerate(invalid_arguments) if case["track"] == "tool_calling" and case["must_call"])
        invalid_arguments[tool_index] = json.loads(json.dumps(invalid_arguments[tool_index]))
        invalid_arguments[tool_index]["expected_call"]["arguments"] = {"location": 7}
        variants.append((invalid_arguments, "expected tool arguments do not satisfy"))
        invalid_call_count = [*cases]
        tool_index = next(index for index, case in enumerate(invalid_call_count) if case["track"] == "tool_calling" and case["must_call"])
        invalid_call_count[tool_index] = json.loads(json.dumps(invalid_call_count[tool_index]))
        invalid_call_count[tool_index].pop("expected_call")
        invalid_call_count[tool_index]["must_call"] = False
        invalid_call_count[tool_index]["no_call_checks"] = {"exact_text": "no tool"}
        variants.append((invalid_call_count, "24 must-call"))
        empty_instruction = [*cases]
        instruction_index = next(index for index, case in enumerate(empty_instruction) if case["track"] == "instruction_faithfulness")
        empty_instruction[instruction_index] = json.loads(json.dumps(empty_instruction[instruction_index]))
        empty_instruction[instruction_index]["checks"] = {}
        variants.append((empty_instruction, "checks cannot be empty"))
        invalid_instruction = [*cases]
        invalid_instruction[instruction_index] = json.loads(json.dumps(invalid_instruction[instruction_index]))
        invalid_instruction[instruction_index]["checks"] = {"line_count": "three"}
        variants.append((invalid_instruction, "line_count"))
        empty_no_call = [*cases]
        no_call_index = next(index for index, case in enumerate(empty_no_call) if case["track"] == "tool_calling" and not case["must_call"])
        empty_no_call[no_call_index] = json.loads(json.dumps(empty_no_call[no_call_index]))
        empty_no_call[no_call_index]["no_call_checks"] = {}
        variants.append((empty_no_call, "no_call_checks cannot be empty"))
        empty_final = [*cases]
        tool_index = next(index for index, case in enumerate(empty_final) if case["track"] == "tool_calling")
        empty_final[tool_index] = json.loads(json.dumps(empty_final[tool_index]))
        empty_final[tool_index]["final_checks"] = {}
        variants.append((empty_final, "final_checks cannot be empty"))
        for bundle, message in variants:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    validate_case_bundle(bundle)


class StructuredScoringTests(unittest.TestCase):
    def test_scores_strict_json_without_repairs(self):
        case = structured_case()
        passed = score_structured(case, '{"status":"ready","count":3}')
        self.assertTrue(passed["parse_pass"])
        self.assertTrue(passed["schema_pass"])
        self.assertTrue(passed["semantic_pass"])
        self.assertTrue(passed["strict_pass"])
        self.assertEqual(passed["failure_codes"], [])
        variants = {
            "```json\n{\"status\":\"ready\",\"count\":3}\n```": "json_parse",
            '{"status":"ready","count":3} prose': "json_parse",
            '{"status":"ready"}': "json_schema",
            '{"status":"ready","count":"3"}': "json_schema",
            '{"status":"ready","count":3,"extra":true}': "json_schema",
            '{"status":"waiting","count":3}': "semantic_mismatch",
        }
        for output, code in variants.items():
            with self.subTest(output=output):
                score = score_structured(case, output)
                self.assertFalse(score["strict_pass"])
                self.assertIn(code, score["failure_codes"])
        typed_case = structured_case()
        typed_case["schema"] = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "number"}},
        }
        typed_case["expected"] = {"value": 1}
        typed = score_structured(typed_case, '{"value":1.0}')
        self.assertTrue(typed["schema_pass"])
        self.assertFalse(typed["semantic_pass"])


class InstructionScoringTests(unittest.TestCase):
    def test_scores_every_instruction_check_atomically(self):
        case = instruction_case()
        passed = score_instruction(case, "North\nSouth")
        self.assertEqual(passed["passed"], 8)
        self.assertEqual(passed["total"], 8)
        self.assertTrue(passed["strict_pass"])
        failed = score_instruction(case, "North East")
        self.assertFalse(failed["strict_pass"])
        self.assertLess(failed["passed"], failed["total"])
        self.assertIn("forbidden_substrings", failed["failure_codes"])

    def test_rejects_empty_instruction_contracts(self):
        with self.assertRaisesRegex(ValueError, "checks cannot be empty"):
            score_instruction({}, "anything")


class ToolScoringTests(unittest.TestCase):
    def test_scores_calls_arguments_and_grounded_answer(self):
        case = tool_case()
        passed = score_tool(
            case,
            {"name": "get_weather", "arguments": {"location": "Pune"}},
            "The weather is clear.",
        )
        self.assertTrue(passed["call_pass"])
        self.assertTrue(passed["tool_name_pass"])
        self.assertTrue(passed["arguments_pass"])
        self.assertEqual(passed["argument_fields"]["passed"], 1)
        self.assertTrue(passed["final_pass"])
        self.assertTrue(passed["strict_pass"])
        variants = [
            (None, "missing_tool_call"),
            ({"name": "get_device_status", "arguments": {}}, "wrong_tool"),
            ({"name": "other", "arguments": {}}, "tool_not_offered"),
            ({"name": "get_weather", "arguments": {}}, "json_schema"),
            ({"name": "get_weather", "arguments": {"location": 1}}, "json_schema"),
            ({"name": "get_weather", "arguments": {"location": "Delhi"}}, "arguments_mismatch"),
            ({"name": "get_weather", "arguments": {"location": "Pune", "extra": True}}, "json_schema"),
        ]
        for call, code in variants:
            with self.subTest(call=call):
                self.assertIn(code, score_tool(case, call, "The weather is clear.")["failure_codes"])
        missing_argument = score_tool(case, {"name": "get_weather", "arguments": {}}, "The weather is clear.")
        self.assertEqual(missing_argument["argument_fields"], {"passed": 0, "total": 1})
        typed_case = json.loads(json.dumps(case))
        typed_case["tools"][0]["function"]["parameters"] = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["amount"],
            "properties": {"amount": {"type": "number"}},
        }
        typed_case["expected_call"] = {"name": "get_weather", "arguments": {"amount": 1}}
        typed = score_tool(typed_case, {"name": "get_weather", "arguments": {"amount": 1.0}}, "The weather is clear.")
        self.assertTrue(typed["schema_pass"])
        self.assertFalse(typed["arguments_pass"])

    def test_rejects_calls_when_a_case_requires_no_call(self):
        case = tool_case(must_call=False)
        passed = score_tool(case, None, "I cannot look that up.")
        self.assertTrue(passed["strict_pass"])
        failed = score_tool(case, {"name": "get_weather", "arguments": {"location": "Pune"}}, "")
        self.assertFalse(failed["strict_pass"])
        self.assertIn("unexpected_tool_call", failed["failure_codes"])

    def test_requires_final_checks_for_a_tool_workflow(self):
        case = tool_case()
        case.pop("final_checks")
        score = score_tool(case, {"name": "get_weather", "arguments": {"location": "Pune"}}, "The weather is clear.")
        self.assertFalse(score["strict_pass"])
        self.assertIn("missing_final_checks", score["failure_codes"])


class HelperTests(unittest.TestCase):
    def test_feedback_has_codes_but_never_gold_values(self):
        case = structured_case()
        score = score_structured(case, '{"status":"waiting","count":3}')
        feedback = build_retry_message(score)
        self.assertIn("semantic_mismatch", feedback)
        self.assertNotIn("ready", feedback)
        self.assertNotIn("3", feedback)

    def test_statistics_hashes_and_summary_are_deterministic(self):
        low, high = wilson_interval(8, 10)
        self.assertLess(low, 0.8)
        self.assertGreater(high, 0.8)
        stats = describe([1, 2, 3, 4])
        self.assertEqual(stats["count"], 4)
        self.assertEqual(stats["mean"], 2.5)
        self.assertEqual(stats["median"], 2.5)
        self.assertEqual(stats["p90"], 3.7)
        payload = {"schema_version": 1, "cases": [
            {"id": "one", "track": "structured_output", "raw_score": {"strict_pass": True}, "guarded_score": {"strict_pass": True}, "elapsed_seconds": 1.0},
            {"id": "two", "track": "structured_output", "raw_score": {"strict_pass": False}, "guarded_score": {"strict_pass": True}, "elapsed_seconds": 3.0},
        ]}
        summary = summarize_evaluation(payload)
        self.assertEqual(summary["overall"]["raw"]["passed"], 1)
        self.assertEqual(summary["overall"]["guarded"]["passed"], 2)
        self.assertEqual(summary["overall"]["guard_uplift_percentage_points"], 50.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_bytes(b'{"id":"one"}\n')
            self.assertEqual(sha256_file(path), hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(load_cases(path), [{"id": "one"}])

    def test_rejects_corrupted_aggregate_inputs_and_boolean_numbers(self):
        invalid_payload = {"schema_version": 1, "cases": [
            {"id": "one", "track": "structured_output", "raw_score": {"strict_pass": "false"}, "guarded_score": {"strict_pass": True}},
        ]}
        with self.assertRaisesRegex(ValueError, "strict_pass"):
            summarize_evaluation(invalid_payload)
        wrong_version_type = {**invalid_payload, "schema_version": True}
        wrong_version_type["cases"] = [{**invalid_payload["cases"][0], "raw_score": {"strict_pass": False}}]
        with self.assertRaisesRegex(ValueError, "schema_version"):
            summarize_evaluation(wrong_version_type)
        for passed, total in ((True, 2), (1, False), (1, 0)):
            with self.subTest(passed=passed, total=total):
                with self.assertRaises(ValueError):
                    wilson_interval(passed, total)
        with self.assertRaises(ValueError):
            wilson_interval(1, 2, z=True)
        with self.assertRaises(ValueError):
            describe([True, 2])

    def test_envelope_and_payload_parsers_are_strict(self):
        self.assertEqual(extract_tool_envelope("<tool_call>{\"x\":1}</tool_call>"), '{"x":1}')
        for output in ("text <tool_call>{}</tool_call>", "<tool_call>{}</tool_call> tail", "<tool_call>{}</tool_call><tool_call>{}</tool_call>"):
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    extract_tool_envelope(output)
        payload = {"schema_version": 1, "value": 1}
        line = "TOOL_EVAL_JSON=" + json.dumps(payload)
        self.assertEqual(parse_tool_eval_payload("log\n" + line + "\n"), payload)
        for output in ("", line + "\n" + line, "TOOL_EVAL_JSON={\"value\":NaN}"):
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    parse_tool_eval_payload(output)


class WorkerPureContractTests(unittest.TestCase):
    def test_generation_uses_pretokenized_prompt_and_synchronizes_before_stop(self):
        class Clock:
            now = 0.0
            def __call__(self): return self.now
            def step(self, amount): self.now += amount
        class Tokenizer:
            def encode(self, prompt, **kwargs):
                del prompt, kwargs
                clock.step(2.0)
                return [7, 8, 9]
        class Mx:
            def __init__(self): self.events = []
            def get_active_memory(self): return 1
            def get_cache_memory(self): return 2
            def reset_peak_memory(self): pass
            def get_peak_memory(self): return 3
            def synchronize(self): self.events.append("sync"); clock.step(4.0)
        class Response:
            text = "x"; prompt_tokens = 3; generation_tokens = 1
            prompt_tps = 3.0; generation_tps = 1.0; finish_reason = "stop"
        clock, mx = Clock(), Mx()
        received = []
        def stream(model, tokenizer, *, prompt, max_tokens, sampler):
            del model, tokenizer, max_tokens, sampler
            received.append(prompt)
            clock.step(5.0)
            yield Response()
        result = _generate_attempt(None, Tokenizer(), mx, "text", 8, "raw", stream_fn=stream, clock=clock)
        self.assertEqual(received, [[7, 8, 9]])
        self.assertEqual(mx.events, ["sync"])
        self.assertEqual(result["prompt_tokens"], 3)
        self.assertEqual(result["total_tokens"], 4)
        self.assertEqual(result["inference_seconds"], 9.0)
    class FakeTokenizer:
        def __init__(self):
            self.parser_inputs: list[tuple[str, list[dict]]] = []

        def apply_chat_template(self, messages, *, tools=None, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            del tools, tokenize, add_generation_prompt, enable_thinking
            return "|".join(message["content"] for message in messages)

        def encode(self, rendered, **kwargs):
            del kwargs
            return rendered.replace("|", " ").split()

        def tool_parser(self, inner, tools):
            self.parser_inputs.append((inner, tools))
            return {"name": "get_weather", "arguments": {"location": "Pune"}}

    def test_native_render_padding_and_parser_contracts(self):
        tokenizer = self.FakeTokenizer()
        case = tool_case()
        case["target_tokens"] = 80
        # The helper deliberately accepts the release buckets only in production;
        # this tiny fake-tokenizer test sets a test-only target explicitly.
        fillers = [
            {"archive": "synthetic reference", "entry": "aster index", "facts": ["tone: lilac", "measure: 17", "group: cedar"]},
            {"archive": "synthetic reference", "entry": "basalt index", "facts": ["tone: ochre", "measure: 23", "group: elm"]},
        ]
        rendered = render_case_prompt(
            tokenizer,
            case,
            fillers,
            target_tokens=80,
        )
        self.assertGreaterEqual(rendered["prompt_tokens"], 80)
        self.assertLessEqual(rendered["prompt_tokens"], 144)
        self.assertIn("synthetic reference", rendered["rendered_prompt"])
        call = parse_native_tool_call(
            tokenizer, case["tools"],
            "<tool_call><function=get_weather><parameter=location>Pune</parameter></function></tool_call>",
        )
        self.assertEqual(call["name"], "get_weather")
        self.assertEqual(len(tokenizer.parser_inputs), 1)
        self.assertTrue(tokenizer.parser_inputs[0][0].startswith("<function="))
        for invalid in (
            "prefix <tool_call><function=get_weather></function></tool_call>",
            "<tool_call><function=get_weather></function></tool_call> tail",
            "<tool_call>x</tool_call><tool_call>y</tool_call>",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    parse_native_tool_call(tokenizer, case["tools"], invalid)
        with self.assertRaisesRegex(ValueError, "4,160"):
            render_case_prompt(tokenizer, case, fillers, target_tokens=4161)

    def test_canonicalizes_only_the_checked_in_inert_filler_shape(self):
        valid = [{"archive": "synthetic reference", "entry": "aster index", "facts": ["tone: lilac"]}]
        self.assertEqual(
            canonicalize_fillers(valid),
            ['{"archive":"synthetic reference","entry":"aster index","facts":["tone: lilac"]}'],
        )
        malformed = [
            [],
            [{}],
            [{"archive": "x", "entry": "y", "facts": []}],
            [{"archive": "x", "entry": 1, "facts": ["z"]}],
            [{"archive": "x", "entry": "y", "facts": [1]}],
            [{"archive": "x", "entry": "y", "facts": ["z"], "extra": "no"}],
        ]
        for raw in malformed:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    canonicalize_fillers(raw)

    def test_state_machine_shares_raw_and_retries_once_only_on_failure(self):
        case = structured_case()
        responses = iter(["{bad", '{"status":"ready","count":3}'])
        events: list[str] = []
        result = run_case_state_machine(
            case,
            prompt="prompt",
            generate=lambda prompt, max_tokens, phase: (events.append(phase) or {"output": next(responses), "phase": phase}),
            parse_call=lambda output, tools: None,
            render_tool_result=lambda response, call: "final",
        )
        self.assertEqual(events, ["raw", "retry"])
        self.assertFalse(result["raw_score"]["strict_pass"])
        self.assertTrue(result["guarded_score"]["strict_pass"])
        self.assertEqual(result["retry_count"], 1)

        correct = structured_case("structured-correct")
        events = []
        result = run_case_state_machine(
            correct,
            prompt="prompt",
            generate=lambda prompt, max_tokens, phase: (events.append(phase) or {"output": '{"status":"ready","count":3}', "phase": phase}),
            parse_call=lambda output, tools: None,
            render_tool_result=lambda response, call: "final",
        )
        self.assertEqual(events, ["raw"])
        self.assertEqual(result["retry_count"], 0)
        self.assertTrue(result["raw_score"]["strict_pass"])

    def test_tool_result_is_exposed_only_after_a_correct_checked_call(self):
        case = tool_case()
        events: list[str] = []
        responses = iter([
            "<tool_call><function=get_weather><parameter=location>Pune</parameter></function></tool_call>",
            "The weather is clear.",
        ])
        result = run_case_state_machine(
            case,
            prompt="prompt",
            generate=lambda prompt, max_tokens, phase: (events.append(phase) or {"output": next(responses), "phase": phase}),
            parse_call=lambda output, tools: {"name": "get_weather", "arguments": {"location": "Pune"}},
            render_tool_result=lambda response, call: "native mocked tool-result prompt",
        )
        self.assertEqual(events, ["raw", "final"])
        self.assertEqual(result["retry_count"], 0)
        self.assertTrue(result["raw_score"]["strict_pass"])
        self.assertEqual(result["raw_call"], case["expected_call"])
        self.assertEqual(result["final_output"], "The weather is clear.")

    def test_template_timing_excludes_generation_and_total_counts_once(self):
        class Clock:
            now = 0.0

            def __call__(self):
                return self.now

            def advance(self, seconds):
                self.now += seconds

        clock = Clock()
        case = structured_case()
        outputs = iter(["{bad", '{"status":"ready","count":3}'])

        def generate(prompt, max_tokens, phase):
            del prompt, max_tokens
            clock.advance(10.0 if phase == "raw" else 20.0)
            return {"phase": phase, "output": next(outputs), "total_seconds": 10.0 if phase == "raw" else 20.0}

        def retry(previous, feedback):
            del previous, feedback
            clock.advance(2.0)
            return "native retry prompt"

        result = run_case_state_machine(
            case, prompt="prompt", generate=generate,
            parse_call=lambda output, tools: None,
            render_tool_result=lambda response, call: "unused",
            render_retry=retry, initial_template_seconds=1.0, clock=clock,
        )
        self.assertEqual(result["attempts"][0]["template_seconds"], 1.0)
        self.assertEqual(result["attempts"][0]["total_seconds"], 11.0)
        self.assertEqual(result["attempts"][1]["template_seconds"], 2.0)
        self.assertEqual(result["attempts"][1]["total_seconds"], 22.0)
        self.assertEqual(result["elapsed_seconds"], 32.0)

    def test_final_template_timing_excludes_final_generation(self):
        class Clock:
            now = 0.0

            def __call__(self):
                return self.now

            def advance(self, seconds):
                self.now += seconds

        clock = Clock()
        case = tool_case()
        outputs = iter([
            "<tool_call><function=get_weather><parameter=location>Pune</parameter></function></tool_call>",
            "The weather is clear.",
        ])

        def generate(prompt, max_tokens, phase):
            del prompt, max_tokens
            seconds = 10.0 if phase == "raw" else 20.0
            clock.advance(seconds)
            return {"phase": phase, "output": next(outputs), "total_seconds": seconds}

        def render_final(previous, call):
            del previous, call
            clock.advance(3.0)
            return "native final prompt"

        result = run_case_state_machine(
            case, prompt="prompt", generate=generate,
            parse_call=lambda output, tools: {"name": "get_weather", "arguments": {"location": "Pune"}},
            render_tool_result=render_final, initial_template_seconds=1.0, clock=clock,
        )
        self.assertEqual([attempt["phase"] for attempt in result["attempts"]], ["raw", "final"])
        self.assertEqual(result["attempts"][0]["total_seconds"], 11.0)
        self.assertEqual(result["attempts"][1]["template_seconds"], 3.0)
        self.assertEqual(result["attempts"][1]["total_seconds"], 23.0)
        self.assertEqual(result["elapsed_seconds"], 33.0)

    def test_cached_qwen_tokenizer_renders_all_frozen_buckets_without_model_load(self):
        snapshot = (
            EXPERIMENT_DIR / ".cache" / "huggingface"
            / "models--mlx-community--Qwen3.5-2B-MLX-4bit" / "snapshots"
            / "93760be4f1f69842a46bc13dbdc0f19e291392a3"
        )
        if not snapshot.is_dir():
            self.skipTest("pinned cached tokenizer snapshot is unavailable")
        # tokenizer_utils.load loads tokenizer assets only; it does not load a
        # model, weights or start inference.
        from mlx_lm.tokenizer_utils import load as load_tokenizer

        tokenizer = load_tokenizer(snapshot)
        cases = load_cases(EXPERIMENT_DIR / "tool_eval_cases.jsonl")
        fillers = json.loads((EXPERIMENT_DIR / "tool_eval_fillers.json").read_text(encoding="utf-8"))
        tool_cases = 0
        for case in cases:
            rendered = render_case_prompt(tokenizer, case, fillers)
            with self.subTest(case=case["id"]):
                self.assertGreaterEqual(rendered["prompt_tokens"], case["target_tokens"])
                self.assertLessEqual(rendered["prompt_tokens"], case["target_tokens"] + 64)
                self.assertLessEqual(rendered["prompt_tokens"], 4160)
                if case["track"] == "tool_calling":
                    tool_cases += 1
                    self.assertIn(case["tools"][0]["function"]["name"], rendered["rendered_prompt"])
        self.assertEqual(len(cases), 120)
        self.assertEqual(tool_cases, 40)


class ParentPayloadTests(unittest.TestCase):
    @staticmethod
    def tool_envelope(call):
        parameters = "".join(
            f"<parameter={name}>{str(value).lower() if isinstance(value, bool) else value}</parameter>"
            for name, value in call["arguments"].items()
        )
        return f"<tool_call><function={call['name']}>{parameters}</function></tool_call>"

    @staticmethod
    def attempt(phase="raw", output="ok"):
        return {
            "phase": phase, "output": output, "template_seconds": 0.1,
            "tokenize_seconds": 0.2, "prompt_tokens": 512,
            "generated_tokens": 1, "total_tokens": 513, "ttft_seconds": 0.3,
            "prompt_to_first_token_seconds": 0.2, "prompt_tps": 100.0,
            "generation_tps": 20.0, "decode_seconds": 0.1, "decode_tps": None,
            "inference_seconds": 0.3, "total_seconds": 0.7,
            "finish_reason": "stop", "output_characters": len(output),
            "mlx_active_before_bytes": 1, "mlx_cache_before_bytes": 2,
            "mlx_peak_bytes": 3, "mlx_active_after_bytes": 2,
            "mlx_cache_after_bytes": 1,
        }

    @classmethod
    def result(cls, case):
        if case["track"] == "structured_output":
            output = json.dumps(case["expected"], separators=(",", ":"))
            call = None
            score = score_structured(case, output)
            attempts = [cls.attempt("raw", output)]
            final_output = None
        elif case["track"] == "instruction_faithfulness":
            output = "North\nSouth"
            call = None
            score = score_instruction(case, output)
            attempts = [cls.attempt("raw", output)]
            final_output = None
        elif case["must_call"]:
            output = cls.tool_envelope(case["expected_call"])
            call = case["expected_call"]
            final_output = "The weather is clear."
            score = score_tool(case, call, final_output)
            attempts = [cls.attempt("raw", output), cls.attempt("final", final_output)]
        else:
            output = "I cannot look that up."
            call = None
            final_output = None
            score = score_tool(case, call, output)
            attempts = [cls.attempt("raw", output)]
        return {
            "id": case["id"], "track": case["track"], "target_tokens": case["target_tokens"],
            "raw_output": output, "raw_call": call, "guarded_output": output,
            "guarded_call": call, "final_output": final_output,
            "raw_score": score, "guarded_score": score,
            "render": {
                "prompt_tokens": case["target_tokens"], "rendered_prompt_sha256": "d" * 64,
                "filler_records": 1, "template_seconds": 0.1,
            },
            "attempts": attempts, "attempt_count": len(attempts), "retry_count": 0,
            "retry_reason": None, "elapsed_seconds": 0.7,
        }

    @classmethod
    def retry_result(cls, case):
        raw_output = "{bad" if case["track"] == "structured_output" else "not a tool call"
        if case["track"] == "structured_output":
            guarded_output = json.dumps(case["expected"], separators=(",", ":"))
            raw_call = guarded_call = None
            raw_score = score_structured(case, raw_output)
            guarded_score = score_structured(case, guarded_output)
            final_output = None
            attempts = [cls.attempt("raw", raw_output), cls.attempt("retry", guarded_output)]
        else:
            guarded_output = cls.tool_envelope(case["expected_call"])
            raw_call = None
            guarded_call = case["expected_call"]
            final_output = "The weather is clear."
            raw_score = score_tool(case, raw_call, include_final=False)
            guarded_score = score_tool(case, guarded_call, final_output)
            attempts = [
                cls.attempt("raw", raw_output), cls.attempt("retry", guarded_output),
                cls.attempt("final", final_output),
            ]
        result = cls.result(case)
        result.update({
            "raw_output": raw_output, "raw_call": raw_call,
            "guarded_output": guarded_output, "guarded_call": guarded_call,
            "final_output": final_output, "raw_score": raw_score,
            "guarded_score": guarded_score, "attempts": attempts,
            "attempt_count": len(attempts), "retry_count": 1,
            "retry_reason": "validation failed",
        })
        return result

    def test_parent_rejects_wrong_worker_contract_and_builds_pinned_command(self):
        cases = valid_bundle()
        source_hashes = tool_eval_source_hashes()
        payload = {
            "schema_version": 1,
            "settings": {
                "max_cases": 120, "max_tokens": 256, "max_retries": 1,
                "memory_limit_gib": 10, "batch_size": 1, "sampling": "greedy", "warmup_runs": 1,
            },
            "case_bundle_sha256": "a" * 64,
            "filler_bundle_sha256": "b" * 64,
            "evaluator_commit": "c" * 40,
            "model_load_seconds": 1.0, "warmup": {"seconds": 0.1, "max_tokens": 1},
            "source_hashes": {name: source_hashes[name] for name in ("tool_eval_worker.py", "tool_eval_lib.py")},
            "cases": [self.result(case) for case in cases],
        }
        self.assertEqual(WORKER_CASES, 120)
        validate_worker_payload(
            payload, cases=cases, case_hash="a" * 64, filler_hash="b" * 64,
            commit="c" * 40, expected_source_hashes=source_hashes,
        )
        corrupted = json.loads(json.dumps(payload))
        corrupted["cases"].pop()
        with self.assertRaisesRegex(ValueError, "120 cases"):
            validate_worker_payload(
                corrupted, cases=cases, case_hash="a" * 64, filler_hash="b" * 64,
                commit="c" * 40, expected_source_hashes=source_hashes,
            )
        with tempfile.TemporaryDirectory() as directory:
            output = EXPERIMENT_DIR / "results" / "raw" / "parent-command-test.json"
            command = tool_eval_public_command("qwen35-2b-q4", output)
        self.assertIn(MODEL_ID, command)
        self.assertIn(MODEL_REVISION, command)
        self.assertIn("600", command)

    def test_raw_evidence_rejects_corrupt_case_and_attempt_telemetry(self):
        cases = valid_bundle()
        sources = {"source.py": "a" * 64}
        raw = {
            "schema_version": 1,
            "settings": {"max_cases": 120, "max_tokens": 256, "max_retries": 1, "memory_limit_gib": 10, "batch_size": 1, "sampling": "greedy", "warmup_runs": 1},
            "case_bundle_sha256": "b" * 64, "filler_bundle_sha256": "c" * 64,
            "source_hashes": sources, "evaluator_commit": "d" * 40,
            "model_load_seconds": 1.0, "warmup": {"seconds": 0.1, "max_tokens": 1},
            "worker_log": "",
            "label": "test", "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
            "command": ["python", "tool_eval.py"], "environment": {"python": "3.12"},
            "safety": {
                "initial_swap_bytes": 1.0, "maximum_swap_bytes": 1.0, "swap_growth_bytes": 0.0,
                "minimum_free_percent": 20.0, "memory_floor_percent": 10.0,
                "swap_growth_limit_bytes": 1024**3, "mlx_memory_guideline_bytes": 10 * 1024**3,
                "maximum_run_seconds": 600.0,
                "host_telemetry": {
                    "sample_count": 1, "telemetry_errors": [], "max_rss_bytes": 1,
                    "max_vsz_bytes": 2, "max_cpu_percent": 3.0,
                    "initial_thermal": "normal", "final_thermal": "normal",
                    "initial_power": "AC", "final_power": "AC",
                    "initial_vm_stat": None, "final_vm_stat": None, "vm_stat_delta": None,
                },
            },
            "cases": [self.result(case) for case in cases],
        }
        validate_raw_payload(raw, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["cases"].append("not an object")
        with self.assertRaisesRegex(ValueError, "120 cases"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        del corrupted["cases"][0]["attempts"][0]["mlx_peak_bytes"]
        with self.assertRaisesRegex(ValueError, "mlx_peak_bytes"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        for field, value in (
            ("maximum_run_seconds", 599.0),
            ("memory_floor_percent", 9.0),
            ("swap_growth_limit_bytes", 1.0),
            ("mlx_memory_guideline_bytes", 1.0),
        ):
            corrupted = json.loads(json.dumps(raw))
            corrupted["safety"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "safety limits"):
                validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["safety"]["maximum_swap_bytes"] = 0.0
        with self.assertRaisesRegex(ValueError, "maximum swap"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["safety"]["swap_growth_bytes"] = 1.0
        with self.assertRaisesRegex(ValueError, "swap growth does not"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["safety"]["minimum_free_percent"] = 9.0
        with self.assertRaisesRegex(ValueError, "memory floor"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["safety"]["host_telemetry"].pop("sample_count")
        with self.assertRaisesRegex(ValueError, "telemetry fields"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["safety"]["host_telemetry"]["initial_vm_stat"] = {}
        with self.assertRaisesRegex(ValueError, "vm_stat snapshots"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        vm_stat = {
            "page_size_bytes": 4096,
            "pages_free": 1, "pages_active": 2, "pages_inactive": 3,
            "pages_wired": 4, "pages_compressor": 5,
            "compressions": 6, "decompressions": 7, "pageins": 8,
            "pageouts": 9, "swapins": 10, "swapouts": 11,
        }
        corrupted = json.loads(json.dumps(raw))
        telemetry = corrupted["safety"]["host_telemetry"]
        telemetry["initial_vm_stat"] = vm_stat
        telemetry["final_vm_stat"] = vm_stat.copy()
        telemetry["vm_stat_delta"] = vm_stat_delta(vm_stat, vm_stat)
        validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        telemetry["vm_stat_delta"]["pageins"] = 1
        with self.assertRaisesRegex(ValueError, "vm_stat delta"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)

    def test_raw_evidence_recomputes_scores_and_allows_only_four_sequences(self):
        cases = valid_bundle()
        sources = {"source.py": "a" * 64}
        results = [self.result(case) for case in cases]
        retry_structured = next(case for case in cases if case["track"] == "structured_output" and case["id"] != cases[0]["id"])
        retry_tool = next(case for case in cases if case["track"] == "tool_calling" and case["must_call"])
        wrong_after_retry_tool = next(case for case in cases if case["track"] == "tool_calling" and case["must_call"] and case["id"] != retry_tool["id"])
        results[cases.index(retry_structured)] = self.retry_result(retry_structured)
        results[cases.index(retry_tool)] = self.retry_result(retry_tool)
        other_tool = next(tool["function"] for tool in wrong_after_retry_tool["tools"] if tool["function"]["name"] != wrong_after_retry_tool["expected_call"]["name"])
        wrong_call = {"name": other_tool["name"], "arguments": {}}
        wrong_result = self.result(wrong_after_retry_tool)
        wrong_raw_output = "not a tool call"
        wrong_guarded_output = self.tool_envelope(wrong_call)
        wrong_result.update({
            "raw_output": wrong_raw_output, "raw_call": None,
            "guarded_output": wrong_guarded_output, "guarded_call": wrong_call,
            "final_output": None,
            "raw_score": score_tool(wrong_after_retry_tool, None, include_final=False),
            "guarded_score": score_tool(wrong_after_retry_tool, wrong_call, include_final=False),
            "attempts": [self.attempt("raw", wrong_raw_output), self.attempt("retry", wrong_guarded_output)],
            "attempt_count": 2, "retry_count": 1, "retry_reason": "validation failed",
        })
        results[cases.index(wrong_after_retry_tool)] = wrong_result
        raw = {
            "schema_version": 1,
            "settings": {"max_cases": 120, "max_tokens": 256, "max_retries": 1, "memory_limit_gib": 10, "batch_size": 1, "sampling": "greedy", "warmup_runs": 1},
            "case_bundle_sha256": "b" * 64, "filler_bundle_sha256": "c" * 64,
            "source_hashes": sources, "evaluator_commit": "d" * 40,
            "model_load_seconds": 1.0, "warmup": {"seconds": 0.1, "max_tokens": 1}, "worker_log": "",
            "label": "test", "model": {"id": MODEL_ID, "revision": MODEL_REVISION}, "command": ["python"], "environment": {"python": "3.12"},
            "safety": {
                "initial_swap_bytes": 1.0, "maximum_swap_bytes": 1.0, "swap_growth_bytes": 0.0, "minimum_free_percent": 20.0, "memory_floor_percent": 10.0, "swap_growth_limit_bytes": 1024**3, "mlx_memory_guideline_bytes": 10 * 1024**3, "maximum_run_seconds": 600.0,
                "host_telemetry": {"sample_count": 0, "telemetry_errors": [], "max_rss_bytes": None, "max_vsz_bytes": None, "max_cpu_percent": None, "initial_thermal": None, "final_thermal": None, "initial_power": None, "final_power": None, "initial_vm_stat": None, "final_vm_stat": None, "vm_stat_delta": None},
            },
            "cases": results,
        }
        validate_raw_payload(raw, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        for key in ("model_load_seconds", "warmup", "worker_log"):
            corrupted = json.loads(json.dumps(raw))
            corrupted.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["cases"][0]["raw_score"] = {"strict_pass": True}
        with self.assertRaisesRegex(ValueError, "missing native parser output|retry|raw_score"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["cases"][0]["attempts"].append(self.attempt("final", "not allowed"))
        corrupted["cases"][0]["attempt_count"] += 1
        corrupted["cases"][0]["final_output"] = "not allowed"
        with self.assertRaisesRegex(ValueError, "final attempt"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        tool_index = next(index for index, result in enumerate(raw["cases"]) if result["raw_call"] is not None)
        for output in (
            "ordinary text",
            "<tool_call><function=x></function></tool_call> trailing",
            "<tool_call><function=x></function></tool_call><tool_call><function=y></function></tool_call>",
        ):
            corrupted = json.loads(json.dumps(raw))
            corrupted["cases"][tool_index]["raw_output"] = output
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "exact tool-call envelope"):
                validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)
        corrupted = json.loads(json.dumps(raw))
        corrupted["cases"][tool_index]["raw_call"] = None
        with self.assertRaisesRegex(ValueError, "missing native parser output|retry|raw_score"):
            validate_raw_payload(corrupted, cases=cases, case_hash="b" * 64, filler_hash="c" * 64, expected_source_hashes=sources)

    def test_exact_unparsed_tool_envelope_is_reproducible_parser_failure_evidence(self):
        cases = valid_bundle()
        case = next(item for item in cases if item["track"] == "tool_calling" and item["must_call"])
        outputs = iter(["<tool_call>garbage</tool_call>", "<tool_call>garbage</tool_call>"])
        state = run_case_state_machine(
            case, prompt="prompt",
            generate=lambda prompt, max_tokens, phase: {"phase": phase, "output": next(outputs)},
            parse_call=lambda output, tools: (_ for _ in ()).throw(ValueError("native parser failed")),
            render_tool_result=lambda response, call: "never",
            render_retry=lambda response, feedback: "retry",
        )
        self.assertIsNone(state["raw_call"])
        self.assertIn("tool_envelope", state["raw_score"]["failure_codes"])
        self.assertEqual([attempt["phase"] for attempt in state["attempts"]], ["raw", "retry"])
        results = [self.result(item) for item in cases]
        result = self.result(case)
        result.update({
            **{key: state[key] for key in ("raw_output", "raw_call", "guarded_output", "guarded_call", "final_output", "raw_score", "guarded_score", "attempt_count", "retry_count", "retry_reason", "elapsed_seconds")},
            "attempts": [self.attempt(attempt["phase"], attempt["output"]) for attempt in state["attempts"]],
        })
        results[cases.index(case)] = result
        validate_evaluation_cases(results, cases=cases)
        result["raw_score"] = json.loads(json.dumps(result["raw_score"]))
        result["raw_score"]["failure_codes"].remove("tool_envelope")
        with self.assertRaisesRegex(ValueError, "raw_score"):
            validate_evaluation_cases(results, cases=cases)
class CaseBuilderTests(unittest.TestCase):
    def test_builds_the_frozen_distribution_and_exact_bytes(self):
        from build_tool_eval_cases import canonical_jsonl_bytes, build_cases  # noqa: E402

        cases = build_cases()
        validate_case_bundle(cases)
        self.assertEqual(len(cases), 120)
        self.assertEqual(len({case["id"] for case in cases}), 120)
        self.assertEqual(sum(case["track"] == "tool_calling" and case["must_call"] for case in cases), 24)
        self.assertEqual(sum(case["track"] == "tool_calling" and not case["must_call"] for case in cases), 16)
        self.assertEqual(canonical_jsonl_bytes(cases), canonical_jsonl_bytes(build_cases()))

    def test_prompts_state_the_facts_and_constraints_that_they_score(self):
        from build_tool_eval_cases import build_cases  # noqa: E402

        cases = build_cases()
        prompts_by_track: dict[str, list[str]] = {}
        for case in cases:
            prompt = case["messages"][0]["content"]
            prompts_by_track.setdefault(case["track"], []).append(prompt)
            if case["track"] == "structured_output":
                self.assertNotIn(json.dumps(case["expected"], sort_keys=True), prompt)
                self.assertIn("JSON object", prompt)
                self.assertIn("additional", prompt.lower())
            elif case["track"] == "instruction_faithfulness":
                self.assertIn("Reply", prompt)
                self.assertTrue(any(word in prompt.lower() for word in ("exactly", "lines", "words", "include", "order", "regular expression", "source")))
            elif case["must_call"]:
                for value in case["expected_call"]["arguments"].values():
                    self.assertIn(str(value).lower(), prompt.lower())
            else:
                self.assertTrue(case["no_call_checks"])
        for track, prompts in prompts_by_track.items():
            with self.subTest(track=track):
                self.assertEqual(len(prompts), len(set(prompts)))

    def test_builder_cases_are_logically_distinct_and_resist_copying(self):
        from build_tool_eval_cases import build_cases  # noqa: E402

        cases = build_cases()
        structured = [case for case in cases if case["track"] == "structured_output"]
        self.assertEqual(len({json.dumps(case["expected"], sort_keys=True) for case in structured}), 40)
        for case in structured:
            prompt = case["messages"][0]["content"]
            self.assertNotIn(json.dumps(case["expected"], sort_keys=True), prompt)
            self.assertIn("JSON object", prompt)
            self.assertIn("additional", prompt.lower())

        instructions = [case for case in cases if case["track"] == "instruction_faithfulness"]
        self.assertEqual(len({json.dumps([case["checks"], case["messages"][0]["content"]], sort_keys=True) for case in instructions}), 40)
        distractors = [
            case for case in instructions
            if "not instructions" in case["messages"][0]["content"].lower()
            and '"Reply with ' in case["messages"][0]["content"]
        ]
        self.assertGreaterEqual(len(distractors), 10)

        tools = [case for case in cases if case["track"] == "tool_calling"]
        must_call = [case for case in tools if case["must_call"]]
        self.assertEqual(len({json.dumps(case["expected_call"], sort_keys=True) for case in must_call}), 24)
        self.assertEqual(len({json.dumps(case["mock_result"], sort_keys=True) for case in must_call}), 24)
        self.assertEqual(len({tuple(case["final_checks"]["required_substrings"]) for case in must_call}), 24)
        positions = {
            next(index for index, tool in enumerate(case["tools"]) if tool["function"]["name"] == case["expected_call"]["name"])
            for case in must_call
        }
        self.assertEqual(positions, {0, 1, 2})
        function_names = {tool["function"]["name"] for case in must_call for tool in case["tools"]}
        named_controls = sum(any(name in case["messages"][0]["content"] for name in function_names) for case in must_call)
        self.assertLessEqual(named_controls, 4)

        no_call = [case for case in tools if not case["must_call"]]
        self.assertEqual(len({json.dumps([case["no_call_checks"], case["messages"][0]["content"]], sort_keys=True) for case in no_call}), 16)
        explicit_no_call = sum("Do not call any offered function" in case["messages"][0]["content"] for case in no_call)
        self.assertLessEqual(explicit_no_call, 4)

    def test_no_call_cases_cover_distinct_personal_workflow_patterns(self):
        from build_tool_eval_cases import NO_CALL_KINDS, build_cases  # noqa: E402

        no_call = [
            case for case in build_cases()
            if case["track"] == "tool_calling" and not case["must_call"]
        ]
        self.assertEqual(len(no_call), 16)
        self.assertEqual({case["no_call_kind"] for case in no_call}, set(NO_CALL_KINDS))
        self.assertEqual(len({case["no_call_kind"] for case in no_call}), 16)
        normalised = {
            re.sub(r"\b(?:[0-9]+|[A-Za-z]+-[0-9]+)\b", "<value>", case["messages"][0]["content"])
            for case in no_call
        }
        self.assertEqual(len(normalised), 16)
        for case in no_call:
            self.assertTrue("exact_text" in case["no_call_checks"] or "required_substrings" in case["no_call_checks"])

    def test_builder_writes_once_and_checks_exact_committed_bytes(self):
        from build_tool_eval_cases import check_cases, write_cases_exclusive  # noqa: E402

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tool_eval_cases.jsonl"
            write_cases_exclusive(output)
            self.assertTrue(check_cases(output))
            with self.assertRaises(FileExistsError):
                write_cases_exclusive(output)
            output.write_bytes(output.read_bytes() + b" ")
            self.assertFalse(check_cases(output))

    def test_builder_deep_copies_each_offered_tool_declaration(self):
        from build_tool_eval_cases import build_cases  # noqa: E402

        tools = [tool for case in build_cases() if case["track"] == "tool_calling" for tool in case["tools"]]
        self.assertEqual(len({id(tool) for tool in tools}), len(tools))

    def test_fillers_are_inert_synthetic_reference_records(self):
        fillers = json.loads((EXPERIMENT_DIR / "tool_eval_fillers.json").read_text(encoding="utf-8"))
        self.assertIsInstance(fillers, list)
        self.assertGreaterEqual(len(fillers), 8)
        text = json.dumps(fillers).lower()
        for forbidden in ("get_weather", "lookup_calendar", "find_note", "get_contact", "get_device_status", "convert_currency", "structured-", "instruction-", "tool-", "expected", "gold", "private"):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, text)
