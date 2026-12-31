# Experiment records

Each launch of `src/main.py` is a **batch** with its own directory:

```text
logs/<run_group>/<batch_id>/manifest.json
logs/<run_group>/<batch_id>/records.jsonl
```

There are two files for any number of seeds. [ADR 2](adr/0002-isolate-experiment-outputs.md) has the reasons.

## Identities

| Field | Identifies | Unique |
|---|---|---|
| `batch_id` | One launch: UTC start time and a random suffix | Everywhere |
| `trial_id` | One cell of the experiment matrix: `<discount>/<variant>/<seed>` | In a batch. The same trial has the same value in every batch |
| `attempt_id` | One execution of a trial | Everywhere |
| `attempt_id` and `episode` | One training episode and the evaluation after it | Everywhere |

`discount`, `variant` and `seed` are also separate fields. `variant` names the agent, without the discount: a configuration with the discount 0.85 uses the same variant as the one with 0.9. Set it with `TrainingConfig.variant`. The default is `run_group`.

## `manifest.json`

| Field | Content |
|---|---|
| `schema_version` | `1` |
| `batch_id` | Same as the directory name |
| `status` | `started`, then `completed` if every seed completed, or `failed`. A batch that was killed stays `started` |
| `config` | Resolved `TrainingConfig`, without the seed |
| `trials` | `trial_id`, `discount`, `variant` and `seed` of each planned trial |
| `resumes` | `batch_id` of each batch whose trials this batch runs again. Empty for a new launch. See [Recovery](recovery.md). Batches from before recovery do not have this field |
| `source.revision` | Git commit of this repository |
| `source.dirty` | `true` if tracked files changed or there are new files that Git does not ignore |
| `source.lockfile_sha256` | SHA-256 of `uv.lock` |
| `python` | Python version |
| `packages` | Version of every installed package |
| `package_commits` | Commit of each package installed from Git. The version of `goright` does not change between commits, so use this field to identify it |

A `source` value is `null` when it is unknown, for example without Git. A package without an entry in `package_commits` did not come from Git.

## `records.jsonl`

One JSON object per line. The lines of concurrent seeds alternate. Every record has `record`, `batch_id`, `trial_id`, `discount`, `variant`, `seed` and `attempt_id`.

| `record` | Other fields |
|---|---|
| `attempt_start` | `mlflow_run_id`. An attempt that fails before its MLflow run starts does not have this record |
| `episode` | `episode`, `env_step` and the metrics below |
| `attempt_end` | `status`: `completed` or `failed`. A failed one has `error`, the type of the exception. The message is only in the terminal, because it can have a local path |

| Field of an episode | Content |
|---|---|
| `episode` | Number of the training episode, from 1 |
| `env_step` | Training step: `episode` × `n_steps` of the configuration |
| `train/steps`, `eval/steps` | Steps that the episode really took. Fewer than `n_steps` if the environment ended it |
| `train/left_actions`, `eval/left_actions` | Number of left actions |
| `train/total_reward`, `eval/total_reward` | Sum of the rewards |
| `train/discounted_return`, `eval/discounted_return` | Discounted sum of the rewards |
| `train/avg_td_error`, `train/max_td_error` | Mean and maximum of the TD errors |

## Select results

For the trials of the protocol, use the [validator](validation.md): it applies the complete rules and names the attempt of each trial. The code below shows only the basic selection.

Choose a batch, then keep the attempts that have an `attempt_end` record with the status `completed` and all `n_episodes` episodes:

```python
import json
from collections import Counter
from pathlib import Path

batch = Path("logs/goright_bbi/<batch_id>")
manifest = json.loads((batch / "manifest.json").read_text())
assert manifest["schema_version"] == 1

records = []
for line in (batch / "records.jsonl").read_text().splitlines():
    try:
        records.append(json.loads(line))
    except json.JSONDecodeError:
        pass  # A process that is killed while it writes can leave a partial line.

episodes = [row for row in records if row["record"] == "episode"]
count = Counter(row["attempt_id"] for row in episodes)
completed = {
    row["attempt_id"]
    for row in records
    if row["record"] == "attempt_end"
    and row["status"] == "completed"
    and count[row["attempt_id"]] == manifest["config"]["n_episodes"]
}
episodes = [row for row in episodes if row["attempt_id"] in completed]
```

- An attempt without an `attempt_end` record still runs or was interrupted. It is not complete.
- A batch that is `failed` or `started` can have completed attempts. If only the main process is killed, its workers can still complete seeds.
- Compare the completed trials with `trials` in the manifest to find the missing ones.

Files `logs/<run_group>.jsonl` come from older versions. They have no manifest, can mix launches and do not show if a seed completed. Do not combine them with the results of a batch.

## MLflow

MLflow in `mlruns/` is a view to follow the training. Each attempt has one run.

| Batch files | MLflow |
|---|---|
| `batch_id`, `trial_id`, `discount`, `variant`, `seed`, `attempt_id` | Tags with the same names |
| `mlflow_run_id` | Run ID |
| `config` and `seed` | Parameters |
| Metrics of an `episode` record, with `episode`, `env_step` and `seed` | Metrics with the same names. The MLflow step is `env_step` |
| `attempt_end`, `completed` | Status `FINISHED` |
| `attempt_end`, `failed` | Status `FAILED` |
| No `attempt_end` | Status `RUNNING`, also after the process was killed. `FINISHED` or `FAILED` if the run ended but the process was killed before it wrote this record, or could not write it |

`source`, `packages` and the batch status are only in the manifest: find it with the `batch_id` tag. To find the run of an attempt, use the filter `tags.attempt_id = '<attempt_id>'`.

Use the batch files, not MLflow, to decide if an attempt is complete.

## Private information

The batch files have no user name, local path, package URL or error message. The text that you write in a configuration, such as `notes` and `run_group`, is copied without a check, so keep private information out of it.

`mlruns/` is not portable: MLflow writes the user name and absolute paths in it. Do not publish it.
