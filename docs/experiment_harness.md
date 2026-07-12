# Auditable local experiment harness

`experiment_harness.py` is a small execution boundary for multiple research
agents sharing one local GPU. It does not edit or import the scientific
variant. `prepare.py` remains fixed, while each agent is free to edit
`train.py` in its own worktree.

## Object model

```text
Run (immutable source and execution identity)
└── attempt-001 (the only permitted local execution)
```

A Run freezes:

- originating worktree and Git commit/branch;
- an immutable source snapshot and its SHA-256;
- `train.py` and `prepare.py` SHA-256 values;
- the exact Python command and working directory;
- explicit system C/C++ compilers used by PyTorch/Triton builds (so an
  activated Conda environment cannot silently replace them);
- `CUDA_VISIBLE_DEVICES` selection;
- `TIME_BUDGET` read statically from the snapshotted `prepare.py`;
- maximum wall-clock timeout;
- submit-once and no-retry policies.

Changing `train.py`, the command, GPU, or time budget requires a new Run ID.
The harness rejects an existing Run ID and rejects a modified snapshot.

## Files

```text
runs/<run-id>/
├── manifest.json
├── status.json
├── events.jsonl
├── source/
└── attempts/attempt-001/
    ├── attempt.json
    ├── submission.json
    ├── stdout.log
    ├── stderr.log
    ├── metrics.jsonl
    └── summary.json
```

The canonical scientific output remains the final summary printed by
`train.py`. `collect` parses `val_bpb`, `training_seconds`, `total_seconds`,
`peak_vram_mb`, MFU, token count, step count, parameter count, and depth into
structured evidence. A zero-exit process missing `val_bpb`,
`training_seconds`, or `peak_vram_mb` is marked failed instead of successful.
`collect` is idempotent and mirrors its metric/integrity summary into
`status.json`, so agents can inspect a terminal Run with one command.

## Agent workflow

Use a unique Run ID for each variant. The source may be the repository itself,
an independent Git worktree, or another source directory with `train.py`,
`prepare.py`, and `pyproject.toml`.

```bash
python experiment_harness.py prepare agent-a-depth10-20260712T060000Z \
  --source worktrees/agent-a \
  --gpu 0 \
  --wall-timeout-seconds 600

python experiment_harness.py run agent-a-depth10-20260712T060000Z
python experiment_harness.py status agent-a-depth10-20260712T060000Z
python experiment_harness.py logs agent-a-depth10-20260712T060000Z --lines 50
python experiment_harness.py collect agent-a-depth10-20260712T060000Z
```

`prepare` is a harness command; it does **not** execute or modify the repository
`prepare.py`.

All Runs targeting the same GPU use `runs/.locks/gpu-<id>.lock`. Concurrent
agents therefore wait and execute sequentially. The lock covers the complete
training subprocess. Each Run also has a submission marker created atomically;
a second `run` command fails and never creates `attempt-002`.

Failed, timed-out, or incomplete Runs are terminal. The harness has no retry
command. Fixing code or changing an execution field requires a new Run ID.

## Tests

The tests use small fake source trees and never import PyTorch or request a
GPU:

```bash
python -m unittest discover -s tests -v
```

They cover immutable snapshots, metric collection, missing-metric failure,
submit-once behavior, snapshot-tamper rejection, and two agents contending for
the same GPU lock.
