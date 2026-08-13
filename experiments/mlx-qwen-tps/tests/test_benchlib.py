import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_DIR))

from benchlib import (  # noqa: E402
    build_result_record,
    build_worker_command,
    load_quality_prompts,
    parse_benchmark_trials,
    parse_free_percent,
    parse_quality_payload,
    parse_swap_used_bytes,
    percent_change,
    safety_stop_reason,
    summarize_trials,
    validate_revision,
    validate_preflight,
    validate_trial_sequence,
    write_json_exclusive,
)
import bench  # noqa: E402


BENCHMARK_OUTPUT = """\
Running warmup..
Timing with prompt_tokens=2048, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=1234.500, generation_tps=88.250, peak_memory=2.750, total_time=2.100
Trial 2:  prompt_tps=1200.000, generation_tps=90.000, peak_memory=2.800, total_time=2.000
Trial 3:  prompt_tps=1250.000, generation_tps=87.000, peak_memory=2.700, total_time=2.200
Averages: prompt_tps=1228.167, generation_tps=88.417, peak_memory=2.750
"""


class BenchmarkOutputTests(unittest.TestCase):
    def test_parses_only_trial_lines(self):
        trials = parse_benchmark_trials(BENCHMARK_OUTPUT)

        self.assertEqual(len(trials), 3)
        self.assertEqual(trials[0]["trial"], 1)
        self.assertEqual(trials[0]["prompt_tps"], 1234.5)
        self.assertEqual(trials[0]["generation_tps"], 88.25)
        self.assertEqual(trials[0]["peak_memory_gb"], 2.75)
        self.assertEqual(trials[0]["total_time_seconds"], 2.1)

    def test_rejects_trial_with_missing_field(self):
        output = "Trial 1: prompt_tps=10, generation_tps=20, peak_memory=1"

        with self.assertRaisesRegex(ValueError, "total_time"):
            parse_benchmark_trials(output)

    def test_rejects_non_finite_value(self):
        output = (
            "Trial 1: prompt_tps=10, generation_tps=nan, "
            "peak_memory=1, total_time=2"
        )

        with self.assertRaisesRegex(ValueError, "finite"):
            parse_benchmark_trials(output)

    def test_requires_exactly_three_ordered_measured_trials(self):
        trials = parse_benchmark_trials(BENCHMARK_OUTPUT)

        validate_trial_sequence(trials, expected_trials=3)

        for invalid in (
            trials[:2],
            trials + [{**trials[-1], "trial": 4}],
            [trials[0], {**trials[1], "trial": 1}, trials[2]],
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "trial sequence"):
                    validate_trial_sequence(invalid, expected_trials=3)

    def test_summarizes_each_metric(self):
        summary = summarize_trials(parse_benchmark_trials(BENCHMARK_OUTPUT))

        generation = summary["generation_tps"]
        self.assertEqual(generation["median"], 88.25)
        self.assertAlmostEqual(generation["mean"], 88.4166666667)
        self.assertAlmostEqual(generation["stdev"], 1.506928443)
        self.assertEqual(generation["min"], 87.0)
        self.assertEqual(generation["max"], 90.0)

    def test_percent_change_uses_baseline_as_denominator(self):
        self.assertEqual(percent_change(80.0, 100.0), 25.0)

    def test_percent_change_rejects_zero_or_non_finite_values(self):
        for baseline, candidate in ((0.0, 1.0), (1.0, math.inf)):
            with self.subTest(baseline=baseline, candidate=candidate):
                with self.assertRaises(ValueError):
                    percent_change(baseline, candidate)


class SafetyTests(unittest.TestCase):
    def test_parses_memory_pressure_free_percentage(self):
        output = "System-wide memory free percentage: 37%\n"

        self.assertEqual(parse_free_percent(output), 37.0)

    def test_rejects_unrecognised_memory_pressure_output(self):
        with self.assertRaisesRegex(ValueError, "free percentage"):
            parse_free_percent("memory status unknown")

    def test_parses_swap_used_units(self):
        cases = {
            "vm.swapusage: total = 2.00G  used = 1.25G  free = 0.75G": 1.25
            * 1024**3,
            "vm.swapusage: total = 2048.00M  used = 512.50M  free = 1535.50M": 512.5
            * 1024**2,
            "vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M": 0.0,
        }

        for output, expected in cases.items():
            with self.subTest(output=output):
                self.assertEqual(parse_swap_used_bytes(output), expected)

    def test_stops_when_free_memory_falls_below_floor(self):
        reason = safety_stop_reason(
            initial_swap_bytes=0,
            current_swap_bytes=0,
            free_percent=9.9,
        )

        self.assertIn("free memory", reason)

    def test_stops_when_swap_growth_exceeds_one_gibibyte(self):
        reason = safety_stop_reason(
            initial_swap_bytes=256 * 1024**2,
            current_swap_bytes=256 * 1024**2 + 1024**3 + 1,
            free_percent=30,
        )

        self.assertIn("swap grew", reason)

    def test_allows_safe_snapshot(self):
        reason = safety_stop_reason(
            initial_swap_bytes=256 * 1024**2,
            current_swap_bytes=512 * 1024**2,
            free_percent=30,
        )

        self.assertIsNone(reason)


class RunnerContractTests(unittest.TestCase):
    def test_runner_allows_only_reviewed_under_3b_snapshots(self):
        bench.validate_model_selection(
            "mlx-community/Qwen3.5-2B-MLX-4bit",
            "93760be4f1f69842a46bc13dbdc0f19e291392a3",
        )

        with self.assertRaisesRegex(ValueError, "reviewed model snapshot"):
            bench.validate_model_selection(
                "mlx-community/Qwen3.5-27B-MLX-4bit",
                "1" * 40,
            )

    def test_requires_an_immutable_model_revision(self):
        revision = "93760be4f1f69842a46bc13dbdc0f19e291392a3"

        self.assertEqual(validate_revision(revision), revision)
        for invalid in ("main", "abc123", "A" * 40, "g" * 40):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "40-character"):
                    validate_revision(invalid)

    def test_writes_results_exclusively(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            write_json_exclusive(path, {"run": 1})

            with self.assertRaises(FileExistsError):
                write_json_exclusive(path, {"run": 2})

            self.assertEqual(path.read_text(encoding="utf-8"), '{\n  "run": 1\n}\n')

    def test_builds_released_benchmark_worker_command(self):
        command = build_worker_command(
            python_path=Path("/repo/.venv/bin/python"),
            worker_path=Path("/repo/experiments/mlx-qwen-tps/benchmark_worker.py"),
            snapshot_path=Path("/repo/.cache/models/snapshots/abc123"),
            prompt_tokens=2048,
            generation_tokens=128,
            trials=3,
            delay_seconds=5,
            memory_limit_gib=10,
        )

        self.assertEqual(
            command[:2],
            [
                "/repo/.venv/bin/python",
                "/repo/experiments/mlx-qwen-tps/benchmark_worker.py",
            ],
        )
        self.assertIn("--model", command)
        self.assertIn("/repo/.cache/models/snapshots/abc123", command)
        self.assertIn("--memory-limit-gib", command)
        self.assertIn("10", command)
        self.assertIn("-p", command)
        self.assertIn("2048", command)
        self.assertIn("-g", command)
        self.assertIn("128", command)
        self.assertIn("-b", command)
        self.assertIn("1", command)
        self.assertIn("-n", command)
        self.assertIn("3", command)
        self.assertIn("--delay", command)
        self.assertIn("5", command)

    def test_builds_serialisable_result_record(self):
        trials = parse_benchmark_trials(BENCHMARK_OUTPUT)
        record = build_result_record(
            label="baseline-2b-q4-p2048",
            model_id="mlx-community/Qwen3.5-2B-MLX-4bit",
            revision="93760be4f1f69842a46bc13dbdc0f19e291392a3",
            prompt_tokens=2048,
            generation_tokens=128,
            command=["python", "benchmark_worker.py"],
            environment={"python": "3.12.1", "mlx": "0.32.0"},
            trials=trials,
            safety={"initial_swap_bytes": 0, "minimum_free_percent": 55.0},
            raw_output=BENCHMARK_OUTPUT,
        )

        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["label"], "baseline-2b-q4-p2048")
        self.assertEqual(
            record["model"]["revision"],
            "93760be4f1f69842a46bc13dbdc0f19e291392a3",
        )
        self.assertEqual(record["controls"]["batch_size"], 1)
        self.assertEqual(len(record["trials"]), 3)
        self.assertEqual(record["summary"]["generation_tps"]["median"], 88.25)
        self.assertNotIn("/Users/", record["raw_output"])

    def test_preflight_accepts_expected_mac_and_repo_venv(self):
        failures = validate_preflight(
            system="Darwin",
            machine="arm64",
            python_version=(3, 12),
            active_prefix=Path("/repo/.venv"),
            expected_prefix=Path("/repo/.venv"),
            disk_free_bytes=20 * 1024**3,
            free_percent=50,
        )

        self.assertEqual(failures, [])

    def test_preflight_reports_all_unsafe_facts(self):
        failures = validate_preflight(
            system="Linux",
            machine="x86_64",
            python_version=(3, 11),
            active_prefix=Path("/tmp/venv"),
            expected_prefix=Path("/repo/.venv"),
            disk_free_bytes=9 * 1024**3,
            free_percent=9,
        )

        self.assertEqual(len(failures), 5)
        self.assertTrue(any("Darwin arm64" in failure for failure in failures))
        self.assertTrue(any("Python 3.12" in failure for failure in failures))
        self.assertTrue(any("repository .venv" in failure for failure in failures))
        self.assertTrue(any("disk" in failure for failure in failures))
        self.assertTrue(any("memory" in failure for failure in failures))

    def test_loads_quality_prompts_with_stable_ids_and_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(
                '{"id":"one","prompt":"Question?","checks":["correct"]}\n'
                '{"id":"two","prompt":"Code?","checks":["valid Python"]}\n',
                encoding="utf-8",
            )

            prompts = load_quality_prompts(path)

        self.assertEqual([prompt["id"] for prompt in prompts], ["one", "two"])
        self.assertEqual(prompts[0]["checks"], ["correct"])

    def test_rejects_duplicate_quality_prompt_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(
                '{"id":"same","prompt":"One","checks":["a"]}\n'
                '{"id":"same","prompt":"Two","checks":["b"]}\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_quality_prompts(path)

    def test_parses_marked_quality_payload_after_worker_logs(self):
        output = (
            "Safety: MLX memory guideline=10 GiB\n"
            'QUALITY_JSON={"samples":[{"id":"one","output":"answer"}]}\n'
        )

        payload = parse_quality_payload(output)

        self.assertEqual(payload["samples"][0]["output"], "answer")


class SupervisorTests(unittest.TestCase):
    def test_rejects_a_timeout_above_the_safety_cap(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 600"):
            bench.supervise(
                [sys.executable, "-c", "pass"],
                initial_swap_bytes=0,
                max_seconds=601,
            )

    def test_monitor_failure_terminates_and_reaps_child(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "child.pid"
            child = (
                "import os,time,pathlib; "
                f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid())); "
                "time.sleep(30)"
            )
            with mock.patch.object(
                bench, "safety_snapshot", side_effect=RuntimeError("monitor failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "safety monitoring failed"):
                    bench.supervise(
                        [sys.executable, "-c", child],
                        initial_swap_bytes=0,
                        max_seconds=5,
                        poll_seconds=0.05,
                    )

            child_pid = int(pid_path.read_text(encoding="utf-8"))
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_timeout_terminates_and_reaps_child(self):
        with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
            with self.assertRaisesRegex(RuntimeError, "time limit"):
                bench.supervise(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    initial_swap_bytes=0,
                    max_seconds=0.1,
                    poll_seconds=0.02,
                )


if __name__ == "__main__":
    unittest.main()
