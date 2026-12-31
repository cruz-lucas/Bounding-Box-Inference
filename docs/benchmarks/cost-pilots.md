# Cost pilots of the matrix (BBI-25)

Date: 2026-12-31. These are the [cost pilots](../experiments.md#cost-pilots) of protocol 1.0.0: one full-length seed of each of the 14 configurations, and a small concurrent sample. They measure time, memory and disk use only. They are not trials, they never enter the analysis, and they support no conclusion about learning.

**Conclusion: the full matrix is feasible on this host.** With `--max_workers 10`, the 700 trials take about **3.3 hours** of wall time, at most about **2.1 GiB** of memory (upper-bound estimate) and about **0.5 GiB** of disk. No blocker was found. Watch the free disk space before the run (see [Bottlenecks](#bottlenecks-and-risks)).

## Setup

| Item | Value |
|---|---|
| Revision | `bb088dcb77567f7963ea7ac517b30ba4c9e88507`, clean (`source.dirty` is false in every manifest) |
| Lockfile | `uv.lock`, SHA-256 `00317697ce79bb065b6dae3e3d90970391dbd32158e245f4716d5d70db76e71b` |
| Hardware | Apple M4 Pro, 12 cores (8 performance, 4 efficiency), 24 GiB, on AC power |
| Software | macOS 26.7.5, Python 3.13.7, MLflow file store |
| Lengths | 600 episodes of 500 training and 500 evaluation steps per seed, from `configs/experiment_matrix.json` |
| Seeds | 9001 for the 14 pilots. 9101-9104, 9201-9208, 9301-9310 and 9401-9412 for the concurrent sample |

Each pilot ran [`src/pilot.py`](../../src/pilot.py). It takes the settings of a configuration from the matrix and starts the batch with `reproduce.launch`, so it uses the same training loop and the same JSONL and MLflow logging as `src/reproduce.py full`. It then validates the batch and appends one line of measurements to `pilots.jsonl`:

```bash
uv run --no-sync python src/pilot.py --discount 0.9 --variant bbi                       # one seed
uv run --no-sync python src/pilot.py --discount 0.9 --variant bbi --seeds 9301-9310 --max_workers 10
```

The pilots used a copy of `src/pilot.py` outside the checkout, so that the checkout stayed clean and the manifests recorded the revision above. The training code is the same.

**What is measured**:

- **Wall time**: the time of the launch, from the start of the batch to its final status.
- **CPU time**: user and system time of the worker processes.
- **Peak memory**: the peak RSS (`ru_maxrss`) of the parent process and of the largest worker. The total of the process tree was not recorded. The tables estimate it as parent + W × largest worker, an upper bound, because the workers need not peak at the same time.
- **Disk use**: the allocated bytes and the files of the batch directory and of its MLflow runs.

### Separation from the trials

- The pilot seeds are 9001 to 9999. `src/reproduce.py` accepts only 11 to 60, and the full validator reports a pilot batch as `extra`: "seed is not in the matrix".
- The labels are `run_group` `pilot`, MLflow experiment `BBI_pilot`, and the notes "Cost pilot: not a trial, never analyzed".
- The output goes to `logs/pilot/<discount>/<variant>/<batch_id>/`, with its own MLflow store in `logs/pilot/mlruns/`. This directory is never under `logs/<discount>/`, which the matrix run and the validation commands use.

### Validation

Each batch passed the validator in [short-example mode](../validation.md#short-example-mode), which takes the seeds and lengths from the manifest. The full mode would reject the pilot seeds. `src/pilot.py` also requires 600 × 500 lengths and 600 episode rows per seed. All 18 batches are valid:

- the 14 pilots: 600 of 600 episodes each
- the concurrent sample: 2400, 4800, 6000 and 7200 episodes

## Cost by configuration

One seed per configuration, one worker:

| Discount | Variant | Wall s | CPU s | Peak RSS worker MiB | Records KiB | MLflow KiB (files) |
|---|---|---|---|---|---|---|
| 0.9 | `q_learning` | 46.2 | 42.8 | 207.5 | 396 | 376 (44) |
| 0.9 | `perfect` | 115.5 | 114.5 | 200.9 | 396 | 384 (44) |
| 0.9 | `expectation_h2` | 61.5 | 61.2 | 209.4 | 396 | 372 (44) |
| 0.9 | `expectation_h5` | 120.6 | 116.2 | 200.9 | 396 | 368 (44) |
| 0.9 | `sampling_h2` | 64.7 | 64.4 | 214.5 | 396 | 372 (44) |
| 0.9 | `sampling_h5` | 123.4 | 121.9 | 201.7 | 396 | 372 (44) |
| 0.9 | `bbi` | 330.9 | 328.0 | 199.2 | 332 | 380 (44) |
| 0.85 | `q_learning` | 42.8 | 42.0 | 212.6 | 396 | 372 (44) |
| 0.85 | `perfect` | 112.1 | 111.5 | 211.9 | 332 | 372 (44) |
| 0.85 | `expectation_h2` | 59.9 | 59.4 | 214.8 | 396 | 372 (44) |
| 0.85 | `expectation_h5` | 114.8 | 113.9 | 212.5 | 396 | 372 (44) |
| 0.85 | `sampling_h2` | 64.2 | 63.3 | 204.4 | 396 | 372 (44) |
| 0.85 | `sampling_h5` | 123.0 | 121.6 | 203.8 | 396 | 372 (44) |
| 0.85 | `bbi` | 315.6 | 313.3 | 199.6 | 332 | 372 (44) |
| | **Total** | **1695.2** | **1673.9** | | | |

- The parent process peaked at 177.4 to 179.8 MiB.
- The records directory has 2 files: `manifest.json` and `records.jsonl`.
- The terminal output was about 52 KiB per seed. The runner does not store it.

By variant, as the mean of the two discounts per seed and as the projection for 100 trials at one-worker speed:

| Variant | CPU s per seed | CPU h for 100 trials |
|---|---|---|
| `q_learning` | 42.4 | 1.2 |
| `expectation_h2` | 60.3 | 1.7 |
| `sampling_h2` | 63.8 | 1.8 |
| `perfect` | 113.0 | 3.1 |
| `expectation_h5` | 115.0 | 3.2 |
| `sampling_h5` | 121.7 | 3.4 |
| `bbi` | 320.7 | 8.9 |

## Concurrent sample

`0.9/bbi`, the most expensive configuration, with one seed per worker:

| Workers | Wall s | CPU s per seed | Wall-time slowdown | CPU-time ratio | Throughput vs 1 worker | Peak total RSS GiB, upper-bound estimate |
|---|---|---|---|---|---|---|
| 1 | 330.9 | 328.0 | 1.00 | 1.00 | 1.0× | 0.37 |
| 4 | 334.5 | 325.1 | 1.01 | 0.99 | 4.0× | 0.96 |
| 8 | 402.6 | 370.4 | 1.22 | 1.13 | 6.6× | 1.73 |
| 10 | 468.0 | 412.2 | 1.41 | 1.26 | 7.1× | 2.06 |
| 12 | 518.6 | 415.3 | 1.57 | 1.27 | 7.7× | 2.44 |

- Up to 4 workers, scaling is linear.
- Above 8 workers, the efficiency cores and the shared memory bandwidth slow each seed down.
- The estimate is parent + W × largest worker, from `peak_rss_bytes` in `pilots.jsonl`. The parent peaked at about 0.17 GiB and each worker at about 0.19 to 0.20 GiB.

## Projection for the full protocol

The protocol has 700 trials: 210 million training and 210 million evaluation steps.

**Assumptions**:

- Each trial costs what its configuration's pilot cost. The seeds of a configuration differ only in their random streams, and both discounts have nearly the same cost.
- `src/reproduce.py full` runs the configurations one after the other, each with its 50 seeds on up to W workers.
- Every variant slows down under load as `bbi` did in the sample.
- A configuration takes ⌈50 / W⌉ waves, each of (one-worker time) × (wall-time slowdown at W). This is conservative for the last partial wave.
- The host does no other heavy work during the run.

**CPU time**: 1673.9 s × 50 = **23.2 CPU hours** at one-worker speed. Under the slowdown of 10 workers, about **29 CPU hours** of worker time (412 instead of 328 CPU s per BBI seed).

**Wall time**, from the sum of the one-worker times (1695.2 s per seed of all 14 configurations):

| Workers | Waves per configuration | Factor | Wall time of the matrix |
|---|---|---|---|
| 4 | 13 | 13.14 | 6.2 h |
| 8 | 7 | 8.52 | 4.0 h |
| **10** | **5** | **7.07** | **3.3 h** |
| 12 | 5 | 7.84 (about 7.3 with a lighter last wave) | 3.4 to 3.7 h |

**Recommendation: `--max_workers 10`.** It divides 50 seeds into 5 full waves, it is at least as fast as 12, and it leaves two cores for the system. Then 0.9 takes about 1.7 h and 0.85 about 1.6 h, and each discount can run on its own.

**Storage**:

- 0.77 MB allocated per trial: records about 0.40 MB and MLflow about 0.38 MB. For 700 trials this is about **0.50 GiB** (517 MiB).
- About 30,800 files: 44 MLflow files per trial, plus 2 per batch.
- With a saved terminal log, add about 36 MiB (52 KiB per trial).
- Memory at 10 workers: at most about 2.1 GiB of 24 GiB (upper-bound estimate).

## Bottlenecks and risks

- **BBI dominates.** Its two configurations take 38% of the CPU time: 2.6 to 2.8 times an h = 5 variant, and 7.5 times Q-learning. The h = 5 planners take about twice the time of h = 2.
- **Configurations run in sequence**, so every configuration waits for its slowest wave. Seeds of the fast configurations cannot fill the idle workers of a slow one.
- **Heterogeneous cores.** With 12 cores, the gain flattens above 8 workers: 7.1× at 10 and 7.7× at 12.
- **Logging** writes one JSONL row and one MLflow call per episode. Its share of the time was not isolated. Storage is small, but MLflow creates about 31,000 small files.
- **Free disk space.** The data volume had 15 GiB free (97% used) during the pilots. That is about 30 times the projected 0.50 GiB, so it is not a blocker. Free space before a matrix run, because a full disk stops trials (a cause outside the program, see [Errors and corrections](../experiments.md#errors-and-corrections)).
- **Sleep and power.** A run of 3.3 h needs the host awake and on AC power, for example with `caffeinate -i`. A stopped run continues with `--resume`.

No blocker was found for scaling to the 700 trials on this host. The pilots measured the code of `bb088dc`. A matrix run must use one clean revision and one `uv.lock`, as the [protocol](../experiments.md#matrix-runs) requires.

## Raw outputs

The raw outputs are on the pilot host, in `logs/pilot/` of the checkout that ran them. Git ignores them, so they are not in the repository:

- `pilots.jsonl`: one line per batch, with the measured values above: times, `peak_rss_bytes` of the parent and the largest worker, files and bytes. The total RSS columns are computed from it
- `console/`: the terminal output of each pilot
- `<discount>/<variant>/<batch_id>/`: the batches
- `mlruns/`: the MLflow store of `BBI_pilot`

In all, 18 batches: 39 MiB and 2181 files.
