# Matrix run, discount 0.9

Date: 2026-12-31. This is the γ = 0.9 half of a [matrix run](../experiments.md#matrix-runs) of protocol 1.0.0, with seeds 11 to 60 for each of the 7 variants. It records only how the data were made and validated. It reports no learning result and draws no conclusion across discounts.

**Result: valid.** The validator accepts 350 of 350 trials. There were no failed attempts, no retries and no resume.

## Identity

| Item | Value |
|---|---|
| Revision | `fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa` (`main`). `source.dirty` is `false` in every manifest. **The γ = 0.85 batch must use this revision** |
| Lockfile | `uv.lock`, SHA-256 `00317697ce79bb065b6dae3e3d90970391dbd32158e245f4716d5d70db76e71b` |
| Python, packages | Python 3.13.7. `goright` from Git at `808e7699f6fba77eb7ff9ca63cb479875af07101`. Every manifest has the full package list |
| Host | Apple M4 Pro, 12 cores, 24 GiB, the host of the [cost pilots](../benchmarks/cost-pilots.md) |
| Settings | `configs/experiment_matrix.json` as frozen: Q-learning α = 0.05, BBI α = 0.1 and τ = 1. The validator checks that every `config` equals the matrix |
| MLflow experiment | `BBI_matrix` |

| Variant | Batch | Trials | Status |
|---|---|---|---|
| `q_learning` | `20261231T213608Z-c72680b9` | 50 | completed |
| `perfect` | `20261231T214026Z-5fb74685` | 50 | completed |
| `expectation_h2` | `20261231T215150Z-e3dfff12` | 50 | completed |
| `expectation_h5` | `20261231T215805Z-20e6ea85` | 50 | completed |
| `sampling_h2` | `20261231T221133Z-adc6b440` | 50 | completed |
| `sampling_h5` | `20261231T221856Z-856ec602` | 50 | completed |
| `bbi` | `20261231T223223Z-bd508932` | 50 | completed |

## Commands

The run used a fresh clone of the repository, checked out at the revision above, with no local changes. It was run from the repository root. `$BBI_ARTIFACTS` stands for the staging root on the run host.

```bash
git checkout --detach fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa
uv sync --locked
uv run --no-sync python src/reproduce.py full --discount 0.9 --variant all --max_workers 10 \
  --output "$BBI_ARTIFACTS/v1.0.0/gamma-0.9/batches" --dry-run
caffeinate -i uv run --no-sync python src/reproduce.py full --discount 0.9 --variant all --max_workers 10 \
  --output "$BBI_ARTIFACTS/v1.0.0/gamma-0.9/batches"
mv mlruns "$BBI_ARTIFACTS/v1.0.0/gamma-0.9/mlruns"
uv run --no-sync python src/validate.py "$BBI_ARTIFACTS"/v1.0.0/gamma-0.9/batches/0.9/*/*/ \
  --discount 0.9 --revision fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa \
  --report "$BBI_ARTIFACTS/v1.0.0/gamma-0.9/validation-0.9.json"
```

The dry run planned 7 configurations, 350 trials, 210,000 episodes, and 105,000,000 training and 105,000,000 evaluation steps. The run exited with status 0, so `--resume` was not needed.

## Validation

`validation-0.9.json`, SHA-256 `ee65e3313c0fe7e4687b68d50045fed2513b461a22e9d4c00c9438fbfe6d0662`:

```text
Validation: VALID, full mode, discounts 0.9, 7 variants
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
| Attempts | 350, one per trial, all `completed`. No batch has a `torn_tail` |

The batches contain no pilot seeds and no trials without a status: all 350 attempts end with an `attempt_end` record.

## Durations

Wall time from 21:36:07 to 23:11:52 UTC: **5745 s (1.60 h)**, with 10 workers. The [cost pilots](../benchmarks/cost-pilots.md) projected about 1.7 h.

| Variant | Wall s |
|---|---|
| `q_learning` | 258 |
| `perfect` | 684 |
| `expectation_h2` | 375 |
| `expectation_h5` | 808 |
| `sampling_h2` | 443 |
| `sampling_h5` | 807 |
| `bbi` | 2369 |

A batch ends when the next one starts, or when the run ends. The resolution is 1 s. `durations.json` has the timestamps.

## Failures, retries and unexpected outcomes

- Failed or interrupted attempts: none. Retries and resumes: none. No seed was discarded.
- The console log has no warnings or errors.
- Unexpected outcomes: none in the run itself. The learning results were not analyzed here.

<a id="locate-the-data-bbi-30"></a>

## Locate the data

The data are outside Git, on the run host. Set `BBI_ARTIFACTS` to the staging root there. All paths below are relative to `$BBI_ARTIFACTS/v1.0.0/gamma-0.9/`:

| Path | Content | Portable |
|---|---|---|
| `batches/0.9/<variant>/<batch_id>/manifest.json` | Config, trials, source, Python and package metadata | Yes |
| `batches/0.9/<variant>/<batch_id>/records.jsonl` | Complete learning traces: all 600 episode records of each trial, with attempt start and end | Yes |
| `validation-0.9.json` | Validator report. `trials[].attempt` names the attempt to analyze | Yes |
| `failures-and-retries.json` | Every launch and attempt with its status. No resume and no failed attempts | Yes |
| `durations.json` | Run and batch times | Yes |
| `SHA256SUMS` | SHA-256 of every other file in the directory (15,773 files). Check it with `shasum -a 256 -c SHA256SUMS` from this directory | Yes |
| `mlruns/` | MLflow store of `BBI_matrix`. Point a tracking URI at it to browse | No: it holds the user name and absolute paths |
| `console/run1.log`, `run1.{start,end,exit}` | Terminal output and the exit status of the launch | No: the log holds absolute paths |

The SHA-256 of `SHA256SUMS` is `34f387511659a620f0c827ebbda89afeebe171fd0c9119285134c5c798a7221b`. [`src/analyze.py`](../analysis.md) takes the batch directories, as `"$BBI_ARTIFACTS"/v1.0.0/gamma-0.9/batches/0.9/*/*/`, and validates them first. When the γ = 0.85 batch exists, pass its batches as well.

Sizes: batches 111 MiB, 14 files. MLflow 127 MiB, 15,752 files. Console 18 MiB.
