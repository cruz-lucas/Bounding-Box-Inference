# Validation of a matrix run

The validator checks that the batches of a [matrix run](experiments.md#matrix-runs) hold exactly the selected trials of the [protocol](experiments.md), each with one complete attempt. The analysis uses only data that it accepts. It only reads: it never changes, moves or deletes a file. [ADR 4](adr/0004-define-a-valid-trial.md) has the reasons.

## Run it

Give every batch of the run, for the discounts that you need:

```bash
uv run --no-sync python src/validate.py logs/*/2027*/ --report validation.json
uv run --no-sync python src/validate.py logs/*/2027*/ --discount 0.9 --report validation-0.9.json
```

| Option | Effect |
|---|---|
| `BATCH ...` | Batch directories, `logs/<run_group>/<batch_id>`. Their order does not matter |
| `--discount D` | Select a discount. Repeat it for more. The default is both |
| `--variant V` | Select a variant. Repeat it for more. The default is all seven |
| `--revision SHA` | Every batch must come from this Git commit |
| `--missing FILE` | [Declaration of missing trials](#missing-trials) |
| `--example` | [Short-example mode](#short-example-mode) |
| `--report FILE` | Write the JSON report |
| `--limit N` | Issues shown in the terminal for each class. The report has all of them |

The exit status is 0 when the data are valid and 1 otherwise. A batch that does not belong to the selection makes the result invalid, so give only the batches of the selected discounts and variants.

The terminal shows a summary and the issues of each class:

```text
Validation: INVALID, full mode, discounts 0.9, 7 variants
Trials: 350 expected, 349 valid, 0 declared missing, 1 missing, 0 invalid
Episode rows: 209400 of 210000. Failed attempts: 1
missing (1):
  trial_id 0.9/bbi/17: no completed attempt
```

## A valid trial

A trial is valid when all of these are true:

- **Selected**: its discount, variant and seed are in the selection. In full mode, the seed is 11 to 60.
- **Settings**: the `config` of its batch equals the matrix, except the labels `experiment_name`, `run_group`, `notes` and `debug`.
- **Provenance**: the batch has a known revision and lockfile and no local changes. Every batch of the validation has the same revision, `uv.lock`, Python version, package versions and package commits.
- **One completed attempt**: exactly one attempt of the trial, in any of the batches, has one `attempt_start` and one `attempt_end` with the status `completed`.
- **Every episode once**: that attempt has the episodes 1 to 600, each once, and no other.
- **Values**: in each episode, `train/steps` and `eval/steps` are 500, `env_step` is 500 × `episode`, and every metric is finite. The metrics are the ten keys that `src/train.py` writes, and an episode record has no other field.
- **No issue in its batches**: no batch that planned the trial or has records of it has an issue of its own, such as a line that cannot be read.

Any other attempt is a **failed attempt**: it ended with `failed`, or it has no `attempt_end` (`interrupted`). Failed attempts are not an error, and the report keeps them as the history of their trial. A completed attempt with a defect is not a failed attempt: it makes the trial invalid, because the program writes `completed` only after all episodes.

The last line of `records.jsonl` may be incomplete when a process was killed while it wrote. The validator ignores it and marks the batch with `torn_tail`. It was the last record of its attempt, so that attempt has no `attempt_end` and is not complete. An incomplete line anywhere else is malformed.

## Issues

Every issue has a class. The data are valid only without any issue.

| Class | Meaning | Examples |
|---|---|---|
| `missing` | A selected trial has no completed attempt and no valid declaration | Partial seeds, a crash that was not run again |
| `extra` | Data outside the selection | A batch of the other discount, a pilot seed, a record of a trial that its manifest did not plan, episode 601 |
| `duplicate` | The same data twice | Two completed attempts of a trial, an episode twice, the same batch or attempt in two directories |
| `truncated` | A completed attempt lacks records | Missing episodes, no `attempt_start` |
| `malformed` | A file or record that cannot be read as the schema says | A line that is not JSON, missing or unknown fields, wrong types, a broken manifest |
| `metrics` | Values of a completed attempt are wrong | `NaN`, infinity, 499 steps, wrong `env_step` |
| `stale` | Data from another version or run | `schema_version` other than 1, a file `logs/<run_group>.jsonl` without manifest, a record of another batch, another revision than `--revision` |
| `mixed_protocol` | Data of another protocol, or batches that are not one matrix run | Settings that differ from the matrix, such as a Gin quick experiment or short episodes; another lockfile or package version |
| `provenance` | The source is not known to be clean | `dirty` is not `false`, unknown revision or lockfile |

An issue names the most precise place that it knows: `trial_id`, `batch_id`, `attempt_id` and `line` (line number in `records.jsonl`). The others are `null`.

## Report

`--report` writes one JSON object, with `report_version` 1:

| Field | Content |
|---|---|
| `mode` | `full` or `example` |
| `valid` | `true` when there is no issue |
| `selection` | `discounts` and `variants` |
| `expected` | `trials`, `episodes` and `steps` of each trial, and `episode_rows` = trials × episodes |
| `counts` | Trials that are `valid`, `declared_missing`, `missing` and `invalid`; `episode_rows` of the valid trials; `failed_attempts` |
| `provenance` | `revision` and `lockfile_sha256` of the batches, and the `batch_id` they were compared with |
| `batches` | For each batch: `batch_id`, manifest `status`, `revision`, number of planned `trials` and of `attempts`, `torn_tail` |
| `issues` | Every issue: `class`, `trial_id`, `batch_id`, `attempt_id`, `line`, `detail` |
| `trials` | One entry for each expected trial, below |

An entry of `trials` has `trial_id`, `discount`, `variant`, `seed` and:

| Field | Content |
|---|---|
| `status` | `valid`, `declared_missing`, `missing` or `invalid` |
| `attempt` | `batch_id` and `attempt_id` of the attempt to analyse, only when `valid` |
| `failed_attempts` | Each failed attempt: `batch_id`, `attempt_id`, `status` (`failed` or `interrupted`), `error`, `episodes` (number recorded) and `last_episode` |
| `issues` | The issues of the trial, including those of its batches |

A full matrix run has 700 trials and 420,000 episode rows, or 350 trials and 210,000 rows for one discount.

### Use the report

- **Analysis** reads a report with `mode` = `full` and `valid` = `true`, and only the records of the attempt in each `trials[].attempt`. It counts a `declared_missing` trial as missing. [`src/analyze.py`](analysis.md) does this.
- **Recovery** reads `trials`: run a trial again when its status is `missing`, with the same seed, code and settings. [`src/resume.py`](recovery.md) does this. When it is `invalid`, read its `issues` first. A defect of the data, such as a duplicate or a copied batch, needs a decision about which batches belong to the run. Running the trial again does not remove it. The batch files stay as they are. To leave a batch out, do not pass it to the validator, and report why.

## Missing trials

The protocol allows a [missing trial](experiments.md#matrix-runs) only when it failed twice at the same point and a search found no cause. The manifest cannot say this, so a separate file declares it, and `--missing` gives it:

```json
{
  "schema_version": 1,
  "missing": [
    {
      "trial_id": "0.9/bbi/17",
      "attempts": ["<attempt_id>", "<attempt_id>"],
      "search": "How the cause was searched, and what was found"
    }
  ]
}
```

The validator accepts a declaration when the trial is selected and has no completed attempt, and when its `attempts` are two or more failed attempts of this trial in the given batches, at the same point: the same number of episodes and the same `error`. `search` cannot be empty. Its trial then has the status `declared_missing`, and the data can be valid. Anything else is an issue, and the trial stays `missing`.

## Short-example mode

`--example` checks a short run of the pipeline, such as a few seeds with fewer episodes. It never counts as a reproduction:

- The report has `mode` = `example`, and the terminal says that the data are not a reproduction.
- The expected trials are those that the manifests plan, with any seed. `n_episodes` and `n_steps` come from the manifests, and all batches must have the same ones.
- All other rules are the same.

The same short data fail in full mode, as `mixed_protocol`, `truncated` and `missing`. For example, 3 seeds of BBI with 5 episodes of 50 steps:

```python
# example.py
from bbi.protocol import load_trials
from bbi.utils import TrainingConfig
from train import run_training

if __name__ == "__main__":
    trial = next(t for t in load_trials() if (t.discount, t.variant) == (0.9, "bbi"))
    changes = {"n_episodes": 5, "n_steps": 50, "run_group": "example"}
    run_training(TrainingConfig(**{**trial.parameters, **changes}), n_seeds=3, start_seed=11)
```

Run it with `PYTHONPATH=src uv run --no-sync python example.py` from the repository root, with a clean working tree. Then validate the new batch with `--example --discount 0.9 --variant bbi`.
