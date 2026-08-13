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
    parse_process_snapshot,
    parse_quality_payload,
    parse_size_bytes,
    parse_swap_used_bytes,
    parse_vm_stat,
    percent_change,
    safety_stop_reason,
    summarize_trials,
    validate_revision,
    validate_preflight,
    validate_trial_sequence,
    vm_stat_delta,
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

VM_STAT_OUTPUT = """\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100.
Pages active:                             200.
Pages inactive:                           300.
Pages wired down:                         400.
Pages occupied by compressor:             500.
Compressions:                             600.
Decompressions:                           700.
Pageins:                                  800.
Pageouts:                                 900.
Swapins:                                  1000.
Swapouts:                                 1100.
Translation faults:                       1200.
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


class TelemetryParserTests(unittest.TestCase):
    def test_redacts_private_telemetry_text(self):
        text = (
            "Serial Number: C02TEST12345\n"
            "path=/Users/alice/private-file\n"
            "id=123e4567-e89b-12d3-a456-426614174000"
        )

        redacted = bench.safe_telemetry_text(text)

        self.assertNotIn("C02TEST12345", redacted)
        self.assertNotIn("/Users/alice", redacted)
        self.assertNotIn("123e4567-e89b-12d3-a456-426614174000", redacted)

    def test_parses_macos_size_units_to_bytes(self):
        self.assertEqual(parse_size_bytes("1.5K"), 1536.0)
        self.assertEqual(parse_size_bytes("2M"), 2 * 1024**2)
        self.assertEqual(parse_size_bytes("3.25G"), 3.25 * 1024**3)
        self.assertEqual(parse_size_bytes("4T"), 4 * 1024**4)

    def test_rejects_invalid_macos_sizes(self):
        for value in ("", "-1G", "nanG", "infM", "1P", True, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_size_bytes(value)

    def test_parses_process_snapshot_in_bytes(self):
        snapshot = parse_process_snapshot("  1234  5678  12.5 ")

        self.assertEqual(snapshot["rss_bytes"], 1234 * 1024)
        self.assertEqual(snapshot["vsz_bytes"], 5678 * 1024)
        self.assertEqual(snapshot["cpu_percent"], 12.5)

    def test_rejects_malformed_or_non_finite_process_snapshot(self):
        for output in ("", "1 2", "-1 2 3", "1 2 -3", "1 2 nan", "1 2 inf"):
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    parse_process_snapshot(output)

    def test_parses_vm_stat_raw_counters_and_byte_values(self):
        stats = parse_vm_stat(VM_STAT_OUTPUT)

        self.assertEqual(stats["page_size_bytes"], 16384)
        self.assertEqual(stats["pages_free"], 100)
        self.assertEqual(stats["pages_wired"], 400)
        self.assertEqual(stats["pages_compressor"], 500)
        self.assertEqual(stats["translation_faults"], 1200)
        self.assertEqual(stats["pages_active_bytes"], 200 * 16384)
        self.assertEqual(stats["pages_compressor_bytes"], 500 * 16384)

    def test_rejects_malformed_vm_stat_and_invalid_deltas(self):
        for output in (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: -1.\n",
            "Pages free: 1.\n",
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: nope.\n",
        ):
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    parse_vm_stat(output)

        initial = parse_vm_stat(VM_STAT_OUTPUT)
        invalid_page_size = {**initial, "page_size_bytes": True}
        with self.assertRaises(ValueError):
            vm_stat_delta(invalid_page_size, initial)
        with self.assertRaises(ValueError):
            vm_stat_delta(initial, {**initial, "page_size_bytes": 4096})
        with self.assertRaises(ValueError):
            vm_stat_delta(initial, {**initial, "compressions": 1})

    def test_rejects_header_only_vm_stat(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            parse_vm_stat(
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            )

    def test_rejects_partial_vm_stat_after_normalizing_aliases(self):
        partial = "\n".join(
            line
            for line in VM_STAT_OUTPUT.splitlines()
            if not line.startswith("Pageouts:")
        )

        with self.assertRaisesRegex(ValueError, "pageouts"):
            parse_vm_stat(partial)

    def test_computes_vm_stat_deltas_with_signed_page_counts(self):
        initial = parse_vm_stat(VM_STAT_OUTPUT)
        final = {
            **initial,
            "pages_free": 75,
            "pages_active": 250,
            "pages_inactive": 275,
            "pages_wired": 410,
            "pages_compressor": 550,
            "compressions": 650,
            "decompressions": 720,
            "pageins": 805,
            "pageouts": 902,
            "swapins": 1003,
            "swapouts": 1104,
        }
        delta = vm_stat_delta(initial, final)

        self.assertEqual(delta["pages_free"], -25)
        self.assertEqual(delta["pages_active"], 50)
        self.assertEqual(delta["pages_compressor_bytes"], 50 * 16384)
        self.assertEqual(delta["compressions"], 50)
        self.assertEqual(delta["swapouts"], 4)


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
    def test_essential_safety_probes_use_a_short_explicit_timeout(self):
        with mock.patch.object(
            bench, "checked_output", side_effect=(
                "System-wide memory free percentage: 50%",
                "vm.swapusage: total = 16.00G  used = 0.00M  free = 16.00G",
            )
        ) as checked:
            self.assertEqual(bench.safety_snapshot(), (50.0, 0.0))

        self.assertEqual(
            checked.call_args_list,
            [
                mock.call(["memory_pressure", "-Q"], timeout=bench.SAFETY_PROBE_TIMEOUT_SECONDS),
                mock.call(["sysctl", "vm.swapusage"], timeout=bench.SAFETY_PROBE_TIMEOUT_SECONDS),
            ],
        )

    def test_preflight_fails_closed_when_an_essential_probe_times_out(self):
        with mock.patch.object(
            bench,
            "safety_snapshot",
            side_effect=subprocess.TimeoutExpired(["memory_pressure", "-Q"], 1),
        ):
            with self.assertRaises(subprocess.TimeoutExpired):
                bench.preflight_failures()

    def test_default_supervision_keeps_the_existing_safety_shape_and_skips_telemetry(self):
        with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
            with mock.patch.object(
                bench,
                "checked_output",
                side_effect=AssertionError("optional telemetry must not run"),
            ):
                _, safety = bench.supervise(
                    [sys.executable, "-c", "pass"],
                    initial_swap_bytes=0,
                    max_seconds=1,
                    poll_seconds=0.01,
                )

        self.assertEqual(
            set(safety),
            {
                "initial_swap_bytes",
                "maximum_swap_bytes",
                "swap_growth_bytes",
                "minimum_free_percent",
                "memory_floor_percent",
                "swap_growth_limit_bytes",
                "mlx_memory_guideline_bytes",
                "maximum_run_seconds",
            },
        )

    def test_optional_telemetry_captures_process_maxima_and_host_boundaries(self):
        process_samples = iter(("10 20 1.5", "30 40 2.5", "20 35 2.0"))

        def telemetry_output(command, *, timeout=None):
            if command == ["vm_stat"]:
                return VM_STAT_OUTPUT
            if command == ["pmset", "-g", "therm"]:
                return "Thermal warning: 0"
            if command == ["pmset", "-g", "batt"]:
                return "Now drawing from 'Battery Power'"
            if command[:4] == ["ps", "-o", "rss=,vsz=,%cpu=", "-p"]:
                return next(process_samples, "20 35 2.0")
            raise AssertionError(f"unexpected telemetry command: {command}")

        with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
            with mock.patch.object(bench, "checked_output", side_effect=telemetry_output):
                _, safety = bench.supervise(
                    [sys.executable, "-c", "import time; time.sleep(0.08)"],
                    initial_swap_bytes=0,
                    max_seconds=1,
                    poll_seconds=0.01,
                    capture_host_metrics=True,
                )

        telemetry = safety["host_telemetry"]
        self.assertEqual(telemetry["initial_vm_stat"]["pages_free"], 100)
        self.assertEqual(telemetry["final_vm_stat"]["pages_free"], 100)
        self.assertEqual(telemetry["vm_stat_delta"]["compressions"], 0)
        self.assertEqual(telemetry["initial_thermal"], "Thermal warning: 0")
        self.assertEqual(telemetry["final_power"], "Now drawing from 'Battery Power'")
        self.assertEqual(telemetry["max_rss_bytes"], 30 * 1024)
        self.assertEqual(telemetry["max_vsz_bytes"], 40 * 1024)
        self.assertEqual(telemetry["max_cpu_percent"], 2.5)
        self.assertGreaterEqual(telemetry["sample_count"], 1)
        self.assertEqual(telemetry["telemetry_errors"], [])

    def test_optional_telemetry_records_failures_without_changing_safety_monitoring(self):
        def telemetry_output(command, *, timeout=None):
            if command == ["vm_stat"]:
                return VM_STAT_OUTPUT
            if command == ["pmset", "-g", "therm"]:
                raise subprocess.CalledProcessError(1, command, stderr="private path")
            if command == ["pmset", "-g", "batt"]:
                return "Battery state"
            if command[:4] == ["ps", "-o", "rss=,vsz=,%cpu=", "-p"]:
                return "not a snapshot"
            raise AssertionError(f"unexpected telemetry command: {command}")

        with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
            with mock.patch.object(bench, "checked_output", side_effect=telemetry_output):
                _, safety = bench.supervise(
                    [sys.executable, "-c", "import time; time.sleep(0.04)"],
                    initial_swap_bytes=0,
                    max_seconds=1,
                    poll_seconds=0.01,
                    capture_host_metrics=True,
                )

        telemetry = safety["host_telemetry"]
        self.assertIsNone(telemetry["initial_thermal"])
        self.assertGreaterEqual(len(telemetry["telemetry_errors"]), 2)
        self.assertTrue(all("private path" not in error for error in telemetry["telemetry_errors"]))

    def test_live_child_gets_one_initial_sample_but_no_post_reap_sample(self):
        class Child:
            pid = 321
            returncode: int | None = None

            def poll(self):
                return self.returncode

            def communicate(self, timeout=None):
                self.returncode = 0
                return "", None

        child = Child()
        commands: list[list[str]] = []

        def telemetry_output(command, *, timeout=None):
            commands.append(command)
            if command == ["vm_stat"]:
                return VM_STAT_OUTPUT
            if command[:2] == ["pmset", "-g"]:
                return "state"
            if command[:4] == ["ps", "-o", "rss=,vsz=,%cpu=", "-p"]:
                self.assertIsNone(child.returncode)
                self.assertEqual(len([item for item in commands if item[0] == "ps"]), 1)
                return "5 6 7"
            raise AssertionError(f"unexpected telemetry command: {command}")

        with mock.patch.object(bench.subprocess, "Popen", return_value=child):
            with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
                with mock.patch.object(bench, "checked_output", side_effect=telemetry_output):
                    _, safety = bench.supervise(
                        ["worker"],
                        initial_swap_bytes=0,
                        max_seconds=1,
                        capture_host_metrics=True,
                    )

        self.assertEqual(safety["host_telemetry"]["sample_count"], 1)
        self.assertEqual(len([item for item in commands if item[0] == "ps"]), 1)
        self.assertEqual(safety["host_telemetry"]["telemetry_errors"], [])

    def test_already_exited_quick_child_has_no_process_sample_or_error(self):
        class Child:
            pid = 321
            returncode = 0

            def poll(self):
                return self.returncode

            def communicate(self, timeout=None):
                return "", None

        def telemetry_output(command, *, timeout=None):
            if command == ["vm_stat"]:
                return VM_STAT_OUTPUT
            if command[:2] == ["pmset", "-g"]:
                return "state"
            if command[0] == "ps":
                raise AssertionError("a reaped child must not be sampled")
            raise AssertionError(f"unexpected telemetry command: {command}")

        with mock.patch.object(bench.subprocess, "Popen", return_value=Child()):
            with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
                with mock.patch.object(bench, "checked_output", side_effect=telemetry_output):
                    _, safety = bench.supervise(
                        ["worker"],
                        initial_swap_bytes=0,
                        max_seconds=1,
                        capture_host_metrics=True,
                    )

        telemetry = safety["host_telemetry"]
        self.assertEqual(telemetry["sample_count"], 0)
        self.assertEqual(telemetry["telemetry_errors"], [])

    def test_poll_safety_precedes_bounded_optional_process_telemetry(self):
        class Child:
            pid = 321
            returncode: int | None = None

            def __init__(self):
                self.communicate_calls = 0

            def poll(self):
                return self.returncode

            def communicate(self, timeout=None):
                self.communicate_calls += 1
                if self.communicate_calls == 1:
                    raise subprocess.TimeoutExpired(["worker"], timeout)
                self.returncode = 0
                return "", None

        child = Child()
        events: list[str] = []
        timeouts: list[float | None] = []

        def telemetry_output(command, *, timeout=None):
            timeouts.append(timeout)
            if command == ["vm_stat"]:
                return VM_STAT_OUTPUT
            if command[:2] == ["pmset", "-g"]:
                return "state"
            if command[0] == "ps":
                events.append(f"ps-{child.communicate_calls}")
                return "5 6 7"
            raise AssertionError(f"unexpected telemetry command: {command}")

        def safe_snapshot():
            events.append("safety")
            return 50.0, 0.0

        with mock.patch.object(bench.subprocess, "Popen", return_value=child):
            with mock.patch.object(bench, "safety_snapshot", side_effect=safe_snapshot):
                with mock.patch.object(bench, "checked_output", side_effect=telemetry_output):
                    bench.supervise(
                        ["worker"],
                        initial_swap_bytes=0,
                        max_seconds=1,
                        capture_host_metrics=True,
                    )

        self.assertLess(events.index("safety"), events.index("ps-1"))
        self.assertTrue(
            all(timeout == bench.OPTIONAL_TELEMETRY_TIMEOUT_SECONDS for timeout in timeouts)
        )

    def test_optional_telemetry_timeout_is_bounded_and_nonfatal(self):
        observed_timeouts: list[float | None] = []

        def telemetry_output(command, *, timeout=None):
            observed_timeouts.append(timeout)
            if command == ["pmset", "-g", "therm"]:
                raise subprocess.TimeoutExpired(command, timeout)
            if command == ["vm_stat"]:
                return VM_STAT_OUTPUT
            if command[:2] == ["pmset", "-g"]:
                return "state"
            if command[0] == "ps":
                return "5 6 7"
            raise AssertionError(f"unexpected telemetry command: {command}")

        with mock.patch.object(bench, "safety_snapshot", return_value=(50.0, 0.0)):
            with mock.patch.object(bench, "checked_output", side_effect=telemetry_output):
                _, safety = bench.supervise(
                    [sys.executable, "-c", "pass"],
                    initial_swap_bytes=0,
                    max_seconds=1,
                    capture_host_metrics=True,
                )

        self.assertTrue(
            all(
                timeout == bench.OPTIONAL_TELEMETRY_TIMEOUT_SECONDS
                for timeout in observed_timeouts
            )
        )
        self.assertIn(
            "thermal: TimeoutExpired", safety["host_telemetry"]["telemetry_errors"]
        )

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

    def test_safety_probe_timeout_terminates_and_reaps_child(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "child.pid"
            child = (
                "import os,time,pathlib; "
                f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid())); "
                "time.sleep(30)"
            )
            with mock.patch.object(
                bench,
                "safety_snapshot",
                side_effect=subprocess.TimeoutExpired(["memory_pressure", "-Q"], 1),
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
