# Recovery of interrupted batches

A worker failure, a kill or a power cut stops some trials of a batch. Recovery runs only these trials again, each with its original seed, code and settings, in a new batch. It never changes, moves or deletes an existing batch, so the failed attempts stay as the history of their trial. The [validator](validation.md) decides which trials need to run. [ADR 5](adr/0005-resume-trials-in-a-new-batch.md) has the reasons.

Recovery is opt-in: a launch of `src/main.py` never resumes anything.

## Preview

Give the batches of the trials. The preview runs nothing:

```bash
uv run --no-sync python src/resume.py logs/q_learning/<batch_id> --dry-run
```

```text
Batches: 20270105T101500Z-1a2b3c4d
Skip 48 validated trials.
Run 2 trials again:
  0.9/q_learning/17: failed attempts 1: interrupted after 212 of 600 episodes
  0.9/q_learning/18: not started
```

A trial runs again when the validator gives it the status `missing`: it has no completed attempt. The reason is `not started`, or the history of its failed attempts: `interrupted` (no end record) or `failed` with the type of the exception, and the number of episodes recorded. A validated trial is skipped.

## Resume

Without `--dry-run`, the command shows the same plan and then runs the trials:

```bash
uv run --no-sync python src/resume.py logs/q_learning/<batch_id> --max_workers 8
```

| Option | Effect |
|---|---|
| `BATCH ...` | Batch directories, `logs/<run_group>/<batch_id>`, of one configuration: one discount and one variant |
| `--dry-run` | Show the plan and run nothing |
| `--max_workers N` | Maximum number of parallel workers. The default is the number of CPU cores |

The new batch is in the directory of the latest batch. Its manifest has `resumes`, the `batch_id` of every batch that the plan read, and `trials`, only the trials that run again. A batch from before recovery has no `resumes`.

Give any batch of the trials: the command also reads the batches that it resumes and the batches that resumed it, in the same directories. A second resume of the same batches therefore finds the new batch and schedules no work. With nothing to run, it creates no batch.

The exit status is 0 when every trial completed or none needed to run. It is not 0 when a trial failed again, as for `src/main.py`, and it is 2 when the command refuses to resume. A trial that fails again stays `missing`: resume it once more, or, after two failures at the same point and a search for the cause, [declare it missing](validation.md#missing-trials).

Then validate every batch, the new ones included:

```bash
uv run --no-sync python src/validate.py logs/q_learning/*/ --discount 0.9 --variant q_learning
```

## Refusals

The command runs nothing when:

- **The data have another issue.** Any validator issue other than `missing` stops it: for example two completed attempts of one trial, a broken line, settings that differ from the [matrix](experiments.md), a batch of another configuration, or batches with different revisions, lockfiles or packages. A new attempt does not remove such an issue. Read [Use the report](validation.md#use-the-report).
- **This checkout differs from the batches.** The code (Git revision), `uv.lock`, the Python version, the package versions and the package commits must be the same as in the latest batch, and the working tree must have no local changes.
- **Another resume runs.** A resume holds a lock on the directories of its batches, `.resume.lock`, until it ends. A second one with any of these directories stops at once. The operating system releases the lock when the process ends, also after a kill.

The settings of the trials come from the latest manifest. Short-example batches, with other `n_episodes` and `n_steps`, can be resumed: all their batches must have the same lengths.

## Limits

- The lock works for the processes of one machine, on a file system that supports `flock`.
- Do not resume a batch whose launch still runs: its running attempts look interrupted, and the resume would run them a second time. The validator would then find two completed attempts.
- An attempt restarts from its first episode. There is no checkpoint in an episode or between episodes.
