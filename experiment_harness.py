#!/usr/bin/env python3
"""Auditable, submit-once local experiment harness for autoresearch.

The harness never edits ``prepare.py`` or ``train.py``. ``prepare`` snapshots a
source tree into a durable run directory; ``run`` executes that immutable
snapshot once while holding an exclusive per-GPU file lock.
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


SCHEMA_VERSION = 1
ATTEMPT_ID = "attempt-001"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SUMMARY_KEYS = {
    "val_bpb": float,
    "training_seconds": float,
    "total_seconds": float,
    "peak_vram_mb": float,
    "mfu_percent": float,
    "total_tokens_M": float,
    "num_steps": int,
    "num_params_M": float,
    "depth": int,
}
SNAPSHOT_IGNORES = {
    ".git",
    ".venv",
    "runs",
    "worktrees",
    "results",
    "queue",
    "__pycache__",
    ".pytest_cache",
}


class HarnessError(RuntimeError):
    """An expected harness policy or validation failure."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except FileNotFoundError as exc:
        raise HarnessError(f"missing required file: {path}") from exc
    if not isinstance(value, dict):
        raise HarnessError(f"expected JSON object: {path}")
    return value


def append_event(run_dir: Path, event: str, **payload: Any) -> None:
    record = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": utc_now(),
        "run_id": run_dir.name,
        "attempt_id": ATTEMPT_ID,
        "event": event,
        "payload": payload,
    }
    path = run_dir / "events.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not any(part in SNAPSHOT_IGNORES for part in path.relative_to(root).parts)
        and not path.name.endswith(".pyc")
    )
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def git_value(source: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(source), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def read_training_budget(prepare_py: Path) -> int:
    tree = ast.parse(prepare_py.read_text(encoding="utf-8"), filename=str(prepare_py))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "TIME_BUDGET" for target in targets):
                value_node = node.value
                value = ast.literal_eval(value_node) if value_node is not None else None
                if isinstance(value, int) and value > 0:
                    return value
    raise HarnessError(f"positive integer TIME_BUDGET not found in {prepare_py}")


def snapshot_ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in SNAPSHOT_IGNORES or name.endswith(".pyc")}


def resolve_interpreter(source: Path) -> Path:
    candidate = source / ".venv" / "bin" / "python"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        # Preserve the venv launcher path. Resolving its symlink produces the
        # base interpreter and silently drops the virtualenv site-packages.
        return candidate.absolute()
    return Path(os.path.abspath(sys.executable))


def execution_environment() -> dict[str, str]:
    """Return explicit build settings instead of inheriting an activated Conda CC."""
    environment: dict[str, str] = {}
    for name, candidate in (("CC", "/usr/bin/gcc"), ("CXX", "/usr/bin/g++")):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            environment[name] = candidate
    return environment


def classify_process_failure(*, timed_out: bool, launch_error: str | None,
                             return_code: int | None, stderr_path: Path) -> str | None:
    if timed_out:
        return "timeout"
    if launch_error:
        return "launch"
    if return_code in (None, 0):
        return None
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    if "ModuleNotFoundError:" in stderr or "ImportError:" in stderr:
        return "configuration"
    if "no kernel image is available for execution on the device" in stderr.lower():
        return "configuration"
    if "fatal error:" in stderr and "pyconfig.h: No such file or directory" in stderr:
        return "configuration"
    if "out of memory" in stderr.lower() or "OutOfMemoryError" in stderr:
        return "resource"
    return "process"


def run_paths(runs_root: Path, run_id: str) -> tuple[Path, Path]:
    if not RUN_ID_RE.fullmatch(run_id):
        raise HarnessError("run_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}")
    run_dir = runs_root.resolve() / run_id
    attempt_dir = run_dir / "attempts" / ATTEMPT_ID
    return run_dir, attempt_dir


def update_status(run_dir: Path, state: str, **detail: Any) -> None:
    previous = load_json(run_dir / "status.json") if (run_dir / "status.json").exists() else {}
    status = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "attempt_id": ATTEMPT_ID,
        "state": state,
        "updated_at": utc_now(),
        **{key: value for key, value in previous.items() if key not in {"state", "updated_at"}},
        **detail,
    }
    atomic_write_json(run_dir / "status.json", status)
    append_event(run_dir, "state_changed", state=state, **detail)


def prepare_run(
    runs_root: Path,
    run_id: str,
    source: Path,
    gpu: str,
    wall_timeout_seconds: int,
) -> dict[str, Any]:
    run_dir, attempt_dir = run_paths(runs_root, run_id)
    source = source.resolve()
    if run_dir.exists():
        raise HarnessError(f"run identity already exists: {run_dir}")
    if wall_timeout_seconds <= 0:
        raise HarnessError("wall timeout must be positive")
    for required in ("train.py", "prepare.py", "pyproject.toml"):
        if not (source / required).is_file():
            raise HarnessError(f"source is missing {required}: {source}")

    snapshot = run_dir / "source"
    try:
        attempt_dir.mkdir(parents=True)
        shutil.copytree(source, snapshot, ignore=snapshot_ignore)
        training_budget = read_training_budget(snapshot / "prepare.py")
        train_hash = sha256_file(snapshot / "train.py")
        prepare_hash = sha256_file(snapshot / "prepare.py")
        source_hash = sha256_tree(snapshot)
        interpreter = resolve_interpreter(source)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "project": "autoresearch",
            "run_id": run_id,
            "attempt_id": ATTEMPT_ID,
            "created_at": utc_now(),
            "source": {
                "origin": str(source),
                "snapshot": str(snapshot),
                "git_commit": git_value(source, "rev-parse", "HEAD"),
                "git_branch": git_value(source, "rev-parse", "--abbrev-ref", "HEAD"),
                "source_sha256": source_hash,
                "train_py_sha256": train_hash,
                "prepare_py_sha256": prepare_hash,
            },
            "execution": {
                "command": [str(interpreter), "train.py"],
                "cwd": str(snapshot),
                "environment": execution_environment(),
                "gpu": str(gpu),
                "training_time_budget_seconds": training_budget,
                "wall_timeout_seconds": wall_timeout_seconds,
                "submit_policy": "once",
                "retry_policy": "none",
            },
        }
        atomic_write_json(run_dir / "manifest.json", manifest)
        atomic_write_json(
            attempt_dir / "attempt.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": ATTEMPT_ID,
                "state": "CREATED",
                "created_at": utc_now(),
            },
        )
        for evidence_file in ("stdout.log", "stderr.log", "metrics.jsonl"):
            (attempt_dir / evidence_file).touch()
        atomic_write_json(
            attempt_dir / "summary.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": ATTEMPT_ID,
                "state": "CREATED",
                "collected_at": None,
                "metrics": {},
                "required_metrics_missing": [],
                "parse_errors": [],
            },
        )
        atomic_write_json(
            run_dir / "status.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": ATTEMPT_ID,
                "state": "CREATED",
                "updated_at": utc_now(),
            },
        )
        append_event(
            run_dir,
            "run_prepared",
            source_sha256=source_hash,
            train_py_sha256=train_hash,
            gpu=str(gpu),
            training_time_budget_seconds=training_budget,
            wall_timeout_seconds=wall_timeout_seconds,
        )
        return manifest
    except Exception:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        raise


@contextmanager
def locked_file(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def verify_frozen_source(manifest: dict[str, Any]) -> None:
    snapshot = Path(manifest["source"]["snapshot"])
    actual_source = sha256_tree(snapshot)
    actual_train = sha256_file(snapshot / "train.py")
    if actual_source != manifest["source"]["source_sha256"]:
        raise HarnessError("frozen source snapshot hash changed; refusing submission")
    if actual_train != manifest["source"]["train_py_sha256"]:
        raise HarnessError("frozen train.py hash changed; refusing submission")


def parse_summary(stdout_path: Path) -> tuple[dict[str, int | float], list[str]]:
    values: dict[str, int | float] = {}
    parse_errors: list[str] = []
    if not stdout_path.exists():
        return values, ["stdout.log is missing"]
    for line in stdout_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*:\s*(\S+)\s*$", line)
        if not match or match.group(1) not in SUMMARY_KEYS:
            continue
        key, raw = match.groups()
        converter = SUMMARY_KEYS[key]
        try:
            values[key] = converter(raw)
        except ValueError:
            parse_errors.append(f"invalid {key}: {raw}")
    return values, parse_errors


def collect_run(runs_root: Path, run_id: str) -> dict[str, Any]:
    run_dir, attempt_dir = run_paths(runs_root, run_id)
    manifest = load_json(run_dir / "manifest.json")
    status = load_json(run_dir / "status.json")
    metrics, parse_errors = parse_summary(attempt_dir / "stdout.log")
    required_missing = [key for key in ("val_bpb", "training_seconds", "peak_vram_mb") if key not in metrics]
    integrity = {
        "source_sha256_matches": sha256_tree(Path(manifest["source"]["snapshot"]))
        == manifest["source"]["source_sha256"],
        "train_py_sha256_matches": sha256_file(Path(manifest["source"]["snapshot"]) / "train.py")
        == manifest["source"]["train_py_sha256"],
    }
    metric_record = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": utc_now(),
        "run_id": run_id,
        "attempt_id": ATTEMPT_ID,
        **metrics,
    }
    if metrics:
        with (attempt_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(metric_record, sort_keys=True) + "\n")
    evidence = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "attempt_id": ATTEMPT_ID,
        "state": status["state"],
        "failure_class": status.get("failure_class"),
        "metrics": metrics,
        "required_metrics_missing": required_missing,
        "parse_errors": parse_errors,
        "integrity": integrity,
        "stdout": str(attempt_dir / "stdout.log"),
        "stderr": str(attempt_dir / "stderr.log"),
    }
    previous = load_json(attempt_dir / "summary.json")
    previous_evidence = {key: value for key, value in previous.items() if key != "collected_at"}
    if previous_evidence == evidence and previous.get("collected_at"):
        summary = previous
    else:
        summary = {**evidence, "collected_at": utc_now()}
        atomic_write_json(attempt_dir / "summary.json", summary)
        append_event(
            run_dir,
            "evidence_collected",
            metrics=list(metrics),
            required_metrics_missing=required_missing,
            integrity=integrity,
        )

    status_with_evidence = {
        **status,
        "metrics": metrics,
        "integrity": integrity,
        "evidence_collected_at": summary["collected_at"],
    }
    if status_with_evidence != status:
        atomic_write_json(run_dir / "status.json", status_with_evidence)
    return summary


def execute_run(runs_root: Path, run_id: str) -> dict[str, Any]:
    run_dir, attempt_dir = run_paths(runs_root, run_id)
    manifest = load_json(run_dir / "manifest.json")
    execution = manifest["execution"]
    submission_path = attempt_dir / "submission.json"
    run_lock = run_dir / ".run.lock"
    gpu_lock = runs_root.resolve() / ".locks" / f"gpu-{execution['gpu']}.lock"

    with locked_file(run_lock):
        if submission_path.exists():
            raise HarnessError(f"run already submitted once: {run_id}")
        verify_frozen_source(manifest)
        atomic_write_json(
            submission_path,
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": ATTEMPT_ID,
                "submitted_at": utc_now(),
                "command": execution["command"],
                "gpu": execution["gpu"],
            },
        )
        update_status(run_dir, "QUEUED", gpu=execution["gpu"])
        append_event(run_dir, "gpu_lock_waiting", lock=str(gpu_lock))

    with locked_file(gpu_lock):
        append_event(run_dir, "gpu_lock_acquired", lock=str(gpu_lock))
        try:
            verify_frozen_source(manifest)
        except HarnessError as exc:
            update_status(run_dir, "FAILED", failure_class="identity", reason=str(exc))
            append_event(run_dir, "submission_failed", failure_class="identity", reason=str(exc))
            collect_run(runs_root, run_id)
            raise
        started_at = utc_now()
        update_status(run_dir, "RUNNING", started_at=started_at, gpu=execution["gpu"])
        environment = os.environ.copy()
        environment.update(execution.get("environment", {}))
        environment["CUDA_VISIBLE_DEVICES"] = str(execution["gpu"])
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        stdout_path = attempt_dir / "stdout.log"
        stderr_path = attempt_dir / "stderr.log"
        timed_out = False
        return_code: int | None = None
        launch_error: str | None = None
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            try:
                process = subprocess.Popen(
                    execution["command"],
                    cwd=execution["cwd"],
                    env=environment,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                )
            except OSError as exc:
                launch_error = f"{type(exc).__name__}: {exc}"
                stderr.write((launch_error + "\n").encode())
                stderr.flush()
                append_event(run_dir, "process_launch_failed", reason=launch_error)
            else:
                atomic_write_json(
                    attempt_dir / "attempt.json",
                    {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": run_id,
                        "attempt_id": ATTEMPT_ID,
                        "state": "RUNNING",
                        "pid": process.pid,
                        "started_at": started_at,
                    },
                )
                append_event(run_dir, "process_started", pid=process.pid)
                try:
                    return_code = process.wait(timeout=execution["wall_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        return_code = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        return_code = process.wait()

        finished_at = utc_now()
        state = "TIMEOUT" if timed_out else ("SUCCEEDED" if return_code == 0 else "FAILED")
        failure_class = classify_process_failure(
            timed_out=timed_out, launch_error=launch_error,
            return_code=return_code, stderr_path=stderr_path,
        )
        atomic_write_json(
            attempt_dir / "attempt.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": ATTEMPT_ID,
                "state": state,
                "return_code": return_code,
                "failure_class": failure_class,
                "launch_error": launch_error,
                "started_at": started_at,
                "finished_at": finished_at,
            },
        )
        update_status(
            run_dir,
            state,
            return_code=return_code,
            failure_class=failure_class,
            launch_error=launch_error,
            started_at=started_at,
            finished_at=finished_at,
            gpu=execution["gpu"],
        )
        append_event(
            run_dir,
            "process_exited",
            return_code=return_code,
            timed_out=timed_out,
            failure_class=failure_class,
            launch_error=launch_error,
        )

    summary = collect_run(runs_root, run_id)
    if state == "SUCCEEDED" and summary["required_metrics_missing"]:
        update_status(
            run_dir,
            "FAILED",
            return_code=return_code,
            failure_class="missing_metrics",
            required_metrics_missing=summary["required_metrics_missing"],
        )
        summary = collect_run(runs_root, run_id)
    return summary


def tail_lines(path: Path, count: int) -> list[str]:
    if count <= 0:
        raise HarnessError("--lines must be positive")
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:]


def emit(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="freeze a new immutable run")
    prepare.add_argument("run_id")
    prepare.add_argument("--source", type=Path, default=Path.cwd())
    prepare.add_argument("--gpu", default="0")
    prepare.add_argument("--wall-timeout-seconds", type=int, default=600)

    run = commands.add_parser("run", help="execute a prepared run exactly once")
    run.add_argument("run_id")

    status = commands.add_parser("status", help="show current durable status")
    status.add_argument("run_id")

    logs = commands.add_parser("logs", help="show bounded attempt logs")
    logs.add_argument("run_id")
    logs.add_argument("--stream", choices=("stdout", "stderr", "both"), default="both")
    logs.add_argument("--lines", type=int, default=40)

    collect = commands.add_parser("collect", help="parse final metrics and verify integrity")
    collect.add_argument("run_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            emit(prepare_run(args.runs_root, args.run_id, args.source, args.gpu, args.wall_timeout_seconds))
        elif args.command == "run":
            emit(execute_run(args.runs_root, args.run_id))
        elif args.command == "status":
            run_dir, _ = run_paths(args.runs_root, args.run_id)
            emit(load_json(run_dir / "status.json"))
        elif args.command == "logs":
            _, attempt_dir = run_paths(args.runs_root, args.run_id)
            streams = ("stdout", "stderr") if args.stream == "both" else (args.stream,)
            emit({stream: tail_lines(attempt_dir / f"{stream}.log", args.lines) for stream in streams})
        elif args.command == "collect":
            emit(collect_run(args.runs_root, args.run_id))
        return 0
    except HarnessError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
