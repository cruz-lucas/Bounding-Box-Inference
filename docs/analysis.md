# Analysis of a matrix run

`src/analyze.py` makes the figures and tables of the [protocol](experiments.md) from the batches of a [matrix run](experiments.md#matrix-runs). It trains nothing and needs no network. It validates the batches first and reads only the attempts that a valid full report names ([ADR 4](adr/0004-define-a-valid-trial.md)). It only reads the batches.

## Run it

Give every batch of the run, as to the [validator](validation.md#run-it):

```bash
uv run --no-sync python src/analyze.py logs/*/2027*/ --out analysis/
uv run --no-sync python src/analyze.py logs/*/2027*/ --discount 0.9 --out analysis-0.9/
```

| Option | Effect |
|---|---|
| `BATCH ...` | Batch directories. Their order does not matter |
| `--out DIR` | Directory for the outputs. Files with the same names are replaced |
| `--discount D` | Select a discount. Repeat it for more. The default is both |
| `--revision SHA` | Every batch must come from this Git commit |
| `--missing FILE` | [Declaration of missing trials](validation.md#missing-trials) |

The selection always has all seven variants. The exit status is 0 when the outputs are written and 1 when the evidence is refused.

### Regenerate offline

The outputs depend only on the batch files, the code and the packages of `uv.lock`. To make them again on another machine, without training and without network:

1. Check out the commit of the analysis and install the locked packages once: `uv sync --locked`. Matplotlib is pinned to 3.10.1 in `pyproject.toml`.
2. Copy the batch directories, `logs/<run_group>/<batch_id>/`, and the declaration of missing trials if there is one.
3. Run the command above with `--no-sync`, so that uv does not resolve or download anything.

The same batches give the same `summary.json` and CSV files, whatever the order of the batches or of the lines in `records.jsonl`. The figures use the `Agg` backend and carry no creation date.

## Refused evidence

The analysis writes nothing and exits with 1 when:

- the [validation](validation.md) finds any issue: a missing, duplicated, truncated, malformed or non-finite trial, data of another run or protocol, an unclean source;
- the report is not `full` mode, or not `valid`;
- an episode of a named attempt is absent or repeated, `env_step` is not 500 × `episode`, a return is not finite, or `eval/left_actions` is not an integer from 0 to `eval/steps`. The validator does not check this last range;
- the curves do not align: see [Alignment](#alignment).

A trial that the declaration names as missing is not refused. It counts as missing.

## Measurements

The measure is `eval/discounted_return`, the discounted return of the greedy evaluation after each training episode. The definitions are those of the [protocol](experiments.md#measurements).

- **Per trial first.** The trailing mean of the last 100 episodes, the final-100 mean (episodes 501 to 600) and the area (mean of episodes 1 to 600) are computed separately for each trial.
- **Then across trials.** Mean, sample standard deviation with n − 1, SE = sd / √n, and the 95% interval with the 97.5% quantile of Student's t with n − 1 degrees of freedom. If all values are equal, the interval is that value.
- **Contrasts** are paired by seed, on the seeds that both or all variants have.

### Alignment

Evaluation episode e is plotted at its `env_step`, 500 × e. The trailing mean starts at e = 100 without shorter windows. Every curve must have exactly 501 windows, from step 50,000 to step 300,000, 500 steps apart, and every trial of a configuration the same steps. `summary.json` records this check under `alignment`.

## Outputs

| File | Content |
|---|---|
| `figure1_right_gamma<γ>.png`, `.pdf` | The six baselines: Q-learning, Perfect, Expect and Sample with h = 2 and h = 5 |
| `figure2_left_gamma<γ>.png`, `.pdf` | Q-learning, Perfect and BBI. Partial: the other curves of Figure 2 left are out of scope ([ADR 1](adr/0001-v1-scope.md)) |
| `summary.json` | Every number below, machine-readable |
| `metrics.csv` | Final-100 mean and area of each configuration: n, expected trials, mean, sd, SE, t, lower and upper limit |
| `curves.csv` | Mean and SE of the trailing mean of each configuration at each episode and step |
| `trials.csv` | Final-100 mean, area and left count of the final 100 episodes of each trial |
| `right_actions.csv` | Each evaluation episode of γ = 0.85 with a right action: trial, episode, left count, and whether it is in the final 100 |
| `validation.json` | The validation report that the analysis used |

There is one figure of each kind for each selected discount. The γ = 0.85 figures are the control of Appendix C. Each figure states the discount, the axes, the number of complete trials of each curve (`n = 48 of 50, partial` when some are missing) and that the band is ±1 SE across trials, for display only.

### `summary.json`

`summary_version` is 1.

| Field | Content |
|---|---|
| `protocol_version` | 1.0.0 |
| `measurements`, `alignment` | The lengths and the window, and the checked steps of the curves |
| `configurations` | For each discount and variant: `expected` and `complete` trials, `missing_seeds`, and the intervals `final_mean` and `area` |
| `claims` | `baseline_check`, `claim_1` to `claim_3` (γ = 0.9) and `claim_4` (γ = 0.85), each with its `outcome`, the seeds used, every contrast with its interval, and `limited_by`: why "reproduced" became "partially reproduced" |
| `reported` | Without a verdict, γ = 0.9: difference from the harness with its mark, Perfect − Q-learning, h = 2 − h = 5 for Expect and Sample, and the first episode where the mean curve of Q-learning, Perfect and BBI reaches 0.775 |

An interval has `n`, `mean`, `sd`, `se`, `t`, `lower` and `upper`. With fewer than 2 trials the last five are `null`.

`claim_4` gives for each variant the complete, passing, right-going and missing trials, the share of left actions in the final 100 episodes, and the episodes with a right action in all 600. The evidence is `eval/left_actions`, not the return.

### What the outcomes are

The outcomes apply the [decision rules](experiments.md#decision-rules) of version 1.0.0 to the given batches, without any choice. They are the outcomes of the [matrix run that decides](experiments.md#the-matrix-run-that-decides) only when the batches are that run. The analysis cannot know this, and it does not interpret the results. That is the task of the [results report](results.md).
