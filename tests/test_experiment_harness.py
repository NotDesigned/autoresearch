from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiment_harness as harness  # noqa: E402


SUMMARY = """\
---
val_bpb:          0.997900
training_seconds: 0.1
total_seconds:    0.2
peak_vram_mb:     123.4
mfu_percent:      1.25
total_tokens_M:   0.1
num_steps:        3
num_params_M:     1.5
depth:            2
"""


def make_source(root: Path, train_body: str) -> Path:
    source = root / "source"
    source.mkdir()
    (source / "prepare.py").write_text("TIME_BUDGET = 300\n", encoding="utf-8")
    (source / "train.py").write_text(train_body, encoding="utf-8")
    (source / "pyproject.toml").write_text(
        "[project]\nname='fake-autoresearch'\nversion='0.0.0'\n",
        encoding="utf-8",
    )
    return source


class HarnessTests(unittest.TestCase):
    def test_resolve_interpreter_preserves_virtualenv_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            launcher = source / ".venv" / "bin" / "python"
            launcher.parent.mkdir(parents=True)
            launcher.symlink_to(sys.executable)
            self.assertEqual(harness.resolve_interpreter(source), launcher.absolute())

    def test_import_failure_is_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stderr = Path(temporary) / "stderr.log"
            stderr.write_text("ModuleNotFoundError: No module named 'torch'\n")
            self.assertEqual(harness.classify_process_failure(
                timed_out=False, launch_error=None, return_code=1,
                stderr_path=stderr,
            ), "configuration")

    def test_unsupported_cuda_kernel_is_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stderr = Path(temporary) / "stderr.log"
            stderr.write_text(
                "CUDA error: no kernel image is available for execution on the device\n",
                encoding="utf-8",
            )
            self.assertEqual(harness.classify_process_failure(
                timed_out=False, launch_error=None, return_code=1,
                stderr_path=stderr,
            ), "configuration")

    def test_inductor_header_failure_is_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stderr = Path(temporary) / "stderr.log"
            stderr.write_text(
                "fatal error: x86_64-linux-gnu/python3.10/pyconfig.h: No such file or directory\n",
                encoding="utf-8",
            )
            self.assertEqual(harness.classify_process_failure(
                timed_out=False, launch_error=None, return_code=1,
                stderr_path=stderr,
            ), "configuration")

    def test_prepare_records_explicit_compilers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_source(root, f"print({SUMMARY!r})\n")
            manifest = harness.prepare_run(root / "runs", "compiler", source, "0", 10)
            environment = manifest["execution"]["environment"]
            if Path("/usr/bin/gcc").is_file():
                self.assertEqual(environment["CC"], "/usr/bin/gcc")
            if Path("/usr/bin/g++").is_file():
                self.assertEqual(environment["CXX"], "/usr/bin/g++")

    def test_snapshot_run_collect_and_submit_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_source(root, f"print({SUMMARY!r})\n")
            runs = root / "runs"
            manifest = harness.prepare_run(runs, "baseline", source, "0", 10)

            # The original worktree may move on; the frozen run must not.
            (source / "train.py").write_text("raise RuntimeError('changed')\n", encoding="utf-8")
            summary = harness.execute_run(runs, "baseline")

            self.assertEqual(summary["state"], "SUCCEEDED")
            self.assertEqual(summary["metrics"]["val_bpb"], 0.9979)
            self.assertTrue(summary["integrity"]["source_sha256_matches"])
            status = json.loads((runs / "baseline" / "status.json").read_text())
            self.assertEqual(status["metrics"]["val_bpb"], 0.9979)
            self.assertEqual(manifest["execution"]["submit_policy"], "once")
            self.assertEqual(manifest["execution"]["retry_policy"], "none")
            with self.assertRaisesRegex(harness.HarnessError, "already submitted once"):
                harness.execute_run(runs, "baseline")

    def test_collect_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_source(root, f"print({SUMMARY!r})\n")
            runs = root / "runs"
            harness.prepare_run(runs, "idempotent", source, "0", 10)
            first = harness.execute_run(runs, "idempotent")
            events_path = runs / "idempotent" / "events.jsonl"
            event_count = len(events_path.read_text().splitlines())
            second = harness.collect_run(runs, "idempotent")
            self.assertEqual(second, first)
            self.assertEqual(len(events_path.read_text().splitlines()), event_count)

    def test_success_without_required_metrics_is_failed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_source(root, "print('completed without summary')\n")
            runs = root / "runs"
            harness.prepare_run(runs, "missing-metrics", source, "0", 10)
            summary = harness.execute_run(runs, "missing-metrics")
            status = harness.load_json(runs / "missing-metrics" / "status.json")
            self.assertEqual(summary["state"], "FAILED")
            self.assertEqual(status["failure_class"], "missing_metrics")
            self.assertIn("val_bpb", summary["required_metrics_missing"])

    def test_gpu_lock_serializes_distinct_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "gpu-in-use"
            train = textwrap.dedent(
                f"""
                import os
                import time
                marker = {str(marker)!r}
                fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                try:
                    time.sleep(0.2)
                    print({SUMMARY!r})
                finally:
                    os.unlink(marker)
                """
            )
            source = make_source(root, train)
            runs = root / "runs"
            harness.prepare_run(runs, "agent-a", source, "0", 10)
            harness.prepare_run(runs, "agent-b", source, "0", 10)
            command = [sys.executable, str(ROOT / "experiment_harness.py"), "--runs-root", str(runs), "run"]
            first = subprocess.Popen(command + ["agent-a"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            second = subprocess.Popen(command + ["agent-b"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            first_out, first_err = first.communicate(timeout=10)
            second_out, second_err = second.communicate(timeout=10)
            self.assertEqual((first.returncode, first_err), (0, b""), first_out.decode())
            self.assertEqual((second.returncode, second_err), (0, b""), second_out.decode())
            self.assertFalse(marker.exists())

            for run_id in ("agent-a", "agent-b"):
                status = json.loads((runs / run_id / "status.json").read_text())
                self.assertEqual(status["state"], "SUCCEEDED")

    def test_frozen_snapshot_tampering_blocks_submission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_source(root, f"print({SUMMARY!r})\n")
            runs = root / "runs"
            manifest = harness.prepare_run(runs, "tampered", source, "0", 10)
            Path(manifest["source"]["snapshot"], "train.py").write_text("print('tampered')\n")
            with self.assertRaisesRegex(harness.HarnessError, "source snapshot hash changed"):
                harness.execute_run(runs, "tampered")
            self.assertFalse((runs / "tampered" / "attempts" / "attempt-001" / "submission.json").exists())


if __name__ == "__main__":
    unittest.main()
