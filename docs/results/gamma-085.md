# Matrix run, discount 0.85

Date: 2027-01-01. This is the γ = 0.85 half of a [matrix run](../experiments.md#matrix-runs) of protocol 1.0.0, with seeds 11 to 60 for each of the 7 variants. It records how the data were made and validated, and the greedy left-action counts and discounted returns derived from the records. It gives no claim verdict and draws no conclusion across discounts. The γ = 0.9 half is in [gamma-090.md](gamma-090.md).

**Result: valid.** The validator accepts 350 of 350 trials. There were no failed attempts, no retries and no resume.

## Identity

| Item | Value |
|---|---|
| Revision | `fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa`, the revision of the [γ = 0.9 batch](gamma-090.md). `source.dirty` is `false` in every manifest |
| Lockfile | `uv.lock`, SHA-256 `00317697ce79bb065b6dae3e3d90970391dbd32158e245f4716d5d70db76e71b`, as for γ = 0.9 |
| Python, packages | Python 3.13.7. `goright` from Git at `808e7699f6fba77eb7ff9ca63cb479875af07101`. Every manifest has the full package list |
| Host | Apple M4 Pro, 12 cores, 24 GiB, the host of the γ = 0.9 batch and the [cost pilots](../benchmarks/cost-pilots.md) |
| Settings | `configs/experiment_matrix.json` as frozen: α = 0.2 for every variant, τ = 10 for BBI. The validator checks that every `config` equals the matrix |
| MLflow experiment | `BBI_matrix` |

| Variant | Batch | Trials | Status |
|---|---|---|---|
| `q_learning` | `20270101T002625Z-e6f2c4fc` | 50 | completed |
| `perfect` | `20270101T003110Z-d1094400` | 50 | completed |
| `expectation_h2` | `20270101T004506Z-9855962d` | 50 | completed |
| `expectation_h5` | `20270101T005200Z-e6f809a1` | 50 | completed |
| `sampling_h2` | `20270101T010617Z-4a81a067` | 50 | completed |
| `sampling_h5` | `20270101T011447Z-9455db1d` | 50 | completed |
| `bbi` | `20270101T012949Z-601581b0` | 50 | completed |

## Commands

The run used a new clone of the repository, checked out at the revision above, with no local changes. It was run from the repository root. `$BBI_ARTIFACTS` stands for the staging root on the run host.

```bash
git checkout --detach fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa
uv sync --locked
uv run --no-sync python src/reproduce.py full --discount 0.85 --variant all --max_workers 10 \
  --output "$BBI_ARTIFACTS/v1.0.0/gamma-0.85/batches" --dry-run
caffeinate -i uv run --no-sync python src/reproduce.py full --discount 0.85 --variant all --max_workers 10 \
  --output "$BBI_ARTIFACTS/v1.0.0/gamma-0.85/batches"
mv mlruns "$BBI_ARTIFACTS/v1.0.0/gamma-0.85/mlruns"
uv run --no-sync python src/validate.py "$BBI_ARTIFACTS"/v1.0.0/gamma-0.85/batches/0.85/*/*/ \
  --discount 0.85 --revision fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa \
  --report "$BBI_ARTIFACTS/v1.0.0/gamma-0.85/validation-0.85.json"
```

The dry run planned 7 configurations, 350 trials, 210,000 episodes, and 105,000,000 training and 105,000,000 evaluation steps. The run exited with status 0, so `--resume` was not needed.

## Validation

`validation-0.85.json`, SHA-256 `4b8f9ec9a3a9eae8f26df4c29f868045e50de06a11f9a0732d7c089fce2cecff`:

```text
Validation: VALID, full mode, discounts 0.85, 7 variants
Trials: 350 expected, 350 valid, 0 declared missing, 0 missing, 0 invalid
Episode rows: 210000 of 210000. Failed attempts: 0
```

| Evidence | Value |
|---|---|
| `mode`, `valid` | `full`, `true`, with no issues |
| Distinct successful trials | 350 (`counts.valid`), seeds 11 to 60 for each variant |
| Episodes per trial | 600 (`expected.episodes`) |
| Evaluation records | 210,000 (`counts.episode_rows`) |
| Training steps | 105,000,000: 210,000 rows × 500 (`expected.steps`). A recount of `train/steps` in the records gives the same total |
| Evaluation steps | 105,000,000, by the same count of `eval/steps` |
| `provenance` | revision `fbaf4cb…`, lockfile `00317697…` for all 7 batches |
| Config | α = 0.2 in all 7 manifests, τ = 10 for `bbi` and 1 for the others. It equals the matrix |
| Attempts | 350, one per trial, all `completed`. No batch has a `torn_tail` |

The batches contain no pilot seeds and no trials without a status: all 350 attempts end with an `attempt_end` record.

## Greedy left actions and discounted returns

Derived from `eval/left_actions` and `eval/discounted_return` of the 350 attempts that the validation report names. Each trial has 600 greedy evaluations of 500 steps. So a variant has 2,500,000 evaluation steps in episodes 501 to 600, and 15,000,000 in all 600. A trial passes when it took 50,000 left actions in episodes 501 to 600, as in [claim 4](../experiments.md#claim-4-with-γ--085-the-agents-only-go-left). F is the mean return of episodes 501 to 600 and A is the mean of all 600, each per trial, then averaged over the 50 trials. `left-actions-and-returns.json` in the staging directory has these figures.

| Variant | Passing trials | Left, episodes 501–600 | Left, all 600 | Episodes with a right action | F | A |
|---|---|---|---|---|---|---|
| `q_learning` | 50 | 2,500,000 | 15,000,000 | 0 | 0 | 0 |
| `perfect` | 50 | 2,500,000 | 14,999,889 | 1 | 0 | −0.0000506 |
| `expectation_h2` | 50 | 2,500,000 | 15,000,000 | 0 | 0 | 0 |
| `expectation_h5` | 50 | 2,500,000 | 15,000,000 | 0 | 0 | 0 |
| `sampling_h2` | 50 | 2,500,000 | 15,000,000 | 0 | 0 | 0 |
| `sampling_h5` | 50 | 2,500,000 | 14,999,889 | 1 | 0 | −0.0000644 |
| `bbi` | 50 | 2,500,000 | 14,999,889 | 1 | 0 | −0.0000366 |

Every evaluation return in episodes 501 to 600 is exactly 0. The only non-zero returns are the three episodes below. The repository's `src/analyze.py`, run on the same batches outside the repository, gives the same counts and the same three episodes in `right_actions.csv`.

## Failures, retries and unexpected outcomes

- Failed or interrupted attempts: none. Retries and resumes: none. No seed was discarded.
- The console log has no warnings or errors.
- **Unexpected outcome.** The [harness](../experiments.md) expects all 350 trials to take only left actions in all 600 evaluations. Three trials did not, each in the first evaluation only, after one training episode. From episode 2 on, each took only left actions:

| Trial | Evaluation episode | Left actions | Total reward | Discounted return |
|---|---|---|---|---|
| `0.85/perfect/48` | 1 | 389 of 500 | −111 | −1.5177 |
| `0.85/sampling_h5/21` | 1 | 389 of 500 | −111 | −1.9321 |
| `0.85/bbi/17` | 1 | 389 of 500 | −111 | −1.0966 |

  These episodes are outside the final 100, so all 350 trials still pass. The cause was not investigated here. The three trials stay in the data.

## Durations

Wall time from 00:26:24 to 02:05:00 UTC: **5916 s (1.64 h)**, with 10 workers. The γ = 0.9 batch took 5745 s.

| Variant | Wall s |
|---|---|
| `q_learning` | 285 |
| `perfect` | 836 |
| `expectation_h2` | 414 |
| `expectation_h5` | 857 |
| `sampling_h2` | 510 |
| `sampling_h5` | 902 |
| `bbi` | 2111 |

A batch ends when the next one starts, or when the run ends. The resolution is 1 s. `durations.json` has the timestamps.

<a id="locate-the-data-bbi-30"></a>

## Locate the data

The data are outside Git, on the run host, beside the γ = 0.9 data. Set `BBI_ARTIFACTS` to the staging root there. All paths below are relative to `$BBI_ARTIFACTS/v1.0.0/gamma-0.85/`:

| Path | Content | Portable |
|---|---|---|
| `batches/0.85/<variant>/<batch_id>/manifest.json` | Config, trials, source, Python and package metadata | Yes |
| `batches/0.85/<variant>/<batch_id>/records.jsonl` | Complete learning traces: all 600 episode records of each trial, with attempt start and end | Yes |
| `validation-0.85.json` | Validator report. `trials[].attempt` names the attempt to analyze | Yes |
| `left-actions-and-returns.json` | The figures in [Greedy left actions and discounted returns](#greedy-left-actions-and-discounted-returns), with each episode that has a right action | Yes |
| `failures-and-retries.json` | Every launch and attempt with its status. No resume and no failed attempts | Yes |
| `durations.json` | Run and batch times | Yes |
| `SHA256SUMS` | SHA-256 of every other file in the directory (15,774 files). Check it with `shasum -a 256 -c SHA256SUMS` from this directory | Yes |
| `mlruns/` | MLflow store of `BBI_matrix`. Point a tracking URI at it to browse | No: it holds the user name and absolute paths |
| `console/run1.log`, `run1.{start,end,exit}` | Terminal output and the exit status of the launch | No: the log holds absolute paths |

The SHA-256 of `SHA256SUMS` is `ce62c8071b401efc20da075460f8b29f3f2270b090abb41bef7f70ac94490227`. [`src/analyze.py`](../analysis.md) takes the batch directories of both discounts and validates them first:

```bash
uv run --no-sync python src/analyze.py \
  "$BBI_ARTIFACTS"/v1.0.0/gamma-0.9/batches/0.9/*/*/ \
  "$BBI_ARTIFACTS"/v1.0.0/gamma-0.85/batches/0.85/*/*/ \
  --revision fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa --out analysis/
```

Sizes: batches 111 MiB, 14 files. MLflow 126 MiB, 15,752 files. Console 18 MiB.
