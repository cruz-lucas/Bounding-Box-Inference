# Results: Go-Right, Figures 1 and 2 (v1.0.0)

Date: 2027-01-01. This report gives the outcome of [protocol 1.0.0](experiments.md) for two-light Go-Right with the status indicator, from [Talvitie et al. (2024)](https://arxiv.org/abs/2406.16006). It covers Figure 1 right, the Q-learning, Perfect and BBI curves of Figure 2 left, and the γ = 0.85 control of Appendix C. It does not claim that the complete paper, or all of Figure 2, is reproduced ([ADR 1](adr/0001-v1-scope.md)).

## Summary

| Claim of the paper | Discount | Verdict |
|---|---|---|
| 1. Unselective planning (Expect and Sample, h = 2 and 5) performs poorly | 0.9 | **Reproduced** |
| 2. BBI recovers from this failure | 0.9 | **Reproduced** |
| 3. BBI learns faster than Q-learning | 0.9 | **Reproduced** |
| 4. With γ = 0.85 the agents learn to go left (Appendix C) | 0.85 | **Reproduced** |

- **γ = 0.9.** BBI reaches the final return of Q-learning far earlier: its area under the curve is 0.72 higher (95% interval 0.69 to 0.75). At the end both are equal within the error, 1.56 and 1.51. Expect (h = 2 and 5) and Sample (h = 5) never learn to go right. Sample (h = 2) ends at 0.09. Perfect is best, at 1.79.
- **γ = 0.85.** All 350 trials took only left actions in the final 100 evaluations, and every final return is 0. Three trials, one each of Perfect, Sample (h = 5) and BBI, took right actions in their first evaluation only.
- **Limitations.** The comparison with the paper's figures is by eye, because the authors did not publish their result files. The step sizes come from the paper and the authors' files, and the sweep of Appendix B was not rerun. One matrix run on one host. See [Limitations](#limitations).

![Figure 2 left, partial: Q-learning, Perfect and BBI at γ = 0.9](results/v1.0.0/figure2_left_gamma0.9.png)

*Main figure.* Mean over 50 trials of the trailing mean of 100 greedy evaluations, ±1 standard error across trials (display only). It shows only the Q-learning, Perfect and BBI curves of Figure 2 left. Stable link: [`docs/results/v1.0.0/figure2_left_gamma0.9.png`](results/v1.0.0/figure2_left_gamma0.9.png).

## Evidence and sources

Four sources stay apart, as the [protocol](experiments.md#evidence) requires:

| Source | Used here for |
|---|---|
| **Paper** (arXiv v1, Figures 1, 2 and 7, Tables 1 and 7) | The claims, the parameters, the shape of the curves, compared by eye |
| **Authors' code** at `6cdce26` | Parameters that the paper prints differently (`bin/gor.params`) |
| **Comparison harness** ([review](review.md#comparison-harness)) | Reference values that fixed the baseline check and the boundaries before our trials ran. It is not the paper, and not our measurements |
| **Our trials** | Every number in the tables below, unless a column says otherwise |

## Methods

The algorithm and its variants are explained in the [algorithm guide](algorithm.md). The protocol fixes the trials, measurements and decision rules: [`docs/experiments.md`](experiments.md).

- **Environment.** Two-light Go-Right with the status indicator, [`goright`](https://github.com/cruz-lucas/goright) at `808e769`.
- **Interaction** (§3.2). Each episode has 500 training steps with uniform-random actions, then 500 evaluation steps with the greedy policy and no updates. 600 episodes per trial: 300,000 training and 300,000 evaluation steps. A reset is not a transition.
- **Trials.** 7 variants × 2 discounts × 50 seeds (11 to 60) = 700 trials. Each configuration has **50 complete trials of 50**.
- **Measure.** G is the discounted return of one greedy evaluation, `eval/discounted_return`.
  - Final-100 mean F: mean of G over episodes 501 to 600 of a trial.
  - Area under the curve A: mean of G over episodes 1 to 600 of a trial. This measures learning speed.
  - Curves: trailing mean of 100 evaluations, from episode 100 (step 50,000) to 600 (step 300,000), 501 windows.
  - Left count L: left actions in evaluation episodes 501 to 600, out of 50,000.
- **Uncertainty.** The trial is the unit. Mean across trials, SE = sd / √50, 95% interval with Student's t (2.010). Contrasts are paired by seed.
- **Decision rules.** Those of [protocol 1.0.0](experiments.md#decision-rules), frozen in `f2d4008` before any matrix data existed. They were applied without change.

### Parameters

| Variant | Agent in the paper | h | α, γ = 0.9 | α, γ = 0.85 | Source |
|---|---|---|---|---|---|
| `q_learning` | Q-learning | 1 | **0.05** | 0.2 | γ = 0.9: `bin/gor.params:59`, not Table 1 (see [Deviations](#deviations)). γ = 0.85: Table 7 |
| `perfect` | Perfect | 5 | 0.1 | 0.2 | Tables 1 and 7 |
| `expectation_h2` | Expect (h = 2) | 2 | 0.1 | 0.2 | Tables 1 and 7 |
| `expectation_h5` | Expect (h = 5) | 5 | 0.2 | 0.2 | Tables 1 and 7 |
| `sampling_h2` | Sample (h = 2) | 2 | 0.2 | 0.2 | Tables 1 and 7 |
| `sampling_h5` | Sample (h = 5) | 5 | 0.2 | 0.2 | Tables 1 and 7 |
| `bbi` | BBI | 5 | 0.1, τ = 1 | 0.2, τ = 10 | Tables 1 and 7 |

The values are in [`configs/experiment_matrix.json`](../configs/experiment_matrix.json). The validator checked that every trial's `config` equals the matrix.

## Data

One matrix run decides each discount. Both used revision `fbaf4cb` (`fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa`), without local changes, and the same `uv.lock` (SHA-256 `00317697…`). The data stay outside Git, at `$BBI_ARTIFACTS/v1.0.0/gamma-<discount>`, with checksums. The batch records give every detail:

- γ = 0.9: [`docs/results/gamma-090.md`](results/gamma-090.md)
- γ = 0.85: [`docs/results/gamma-085.md`](results/gamma-085.md)

| Variant | γ = 0.9 batch | γ = 0.85 batch |
|---|---|---|
| `q_learning` | `20261231T213608Z-c72680b9` | `20270101T002625Z-e6f2c4fc` |
| `perfect` | `20261231T214026Z-5fb74685` | `20270101T003110Z-d1094400` |
| `expectation_h2` | `20261231T215150Z-e3dfff12` | `20270101T004506Z-9855962d` |
| `expectation_h5` | `20261231T215805Z-20e6ea85` | `20270101T005200Z-e6f809a1` |
| `sampling_h2` | `20261231T221133Z-adc6b440` | `20270101T010617Z-4a81a067` |
| `sampling_h5` | `20261231T221856Z-856ec602` | `20270101T011447Z-9455db1d` |
| `bbi` | `20261231T223223Z-bd508932` | `20270101T012949Z-601581b0` |

### Exclusions, missing data, failures and reruns

- **Exclusions: none.** No trial or seed was removed. The three γ = 0.85 trials with a right action stay in the data.
- **Missing trials: none.** No declaration of missing trials exists.
- **Failures: none.** 700 attempts, all `completed`. The validator accepts 350 of 350 trials for each discount.
- **Reruns and resumes: none.** Each discount had one launch, which exited with status 0.
- **Other matrix runs: none.** No other matrix run started, so these two runs decide.
- **Not in the analysis.** The [cost pilots](benchmarks/cost-pilots.md) used seeds outside 11 to 60 and decide nothing. The Gin files in `configs/` (100 seeds from 0) are quick experiments, not trials.

## Results, γ = 0.9

All values are from our trials: mean ± SE over 50 trials, with the 95% interval. "Harness" is the reference from the [comparison harness](review.md#comparison-harness), shown for comparison only.

| Variant | F, final-100 mean | 95% interval | A, area | 95% interval | Harness F | Harness A |
|---|---|---|---|---|---|---|
| Q-learning | 1.512 ± 0.041 | 1.431 to 1.594 | 0.564 ± 0.015 | 0.534 to 0.593 | 1.55 ± 0.03 | 0.57 ± 0.01 |
| Perfect | 1.790 ± 0.024 | 1.742 to 1.838 | 1.631 ± 0.010 | 1.611 to 1.651 | 1.75 ± 0.03 | 1.63 ± 0.01 |
| Expect (h = 2) | 0.000 ± 0.000 | 0 | 0.000 ± 0.000 | 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Expect (h = 5) | 0.000 ± 0.000 | 0 | 0.000 ± 0.000 | 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Sample (h = 2) | 0.089 ± 0.012 | 0.064 to 0.114 | 0.093 ± 0.005 | 0.083 to 0.103 | 0.10 ± 0.01 | 0.09 ± 0.01 |
| Sample (h = 5) | 0.000 ± 0.000 | 0 | −0.0001 ± 0.0001 | −0.0003 to 0.0001 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| BBI | 1.564 ± 0.032 | 1.500 to 1.628 | 1.287 ± 0.012 | 1.263 to 1.310 | 1.56 ± 0.03 | 1.30 ± 0.01 |

No variant differs from the harness by more than 0.15 in F or 0.06 in A. The largest differences are +0.040 in F (Perfect) and −0.013 in A (BBI).

![Figure 1 right: the six baselines at γ = 0.9](results/v1.0.0/figure1_right_gamma0.9.png)

*Figure 1 right, all six baselines.* Expect (h = 2 and 5) and Sample (h = 5) stay at 0, under the Sample (h = 2) curve.

### Figure 1 right and Figure 2 left are different comparisons

- **Figure 1 right** of the paper has the six baselines: Q-learning, Perfect, and Expect and Sample with h = 2 and 5. Our figure has the same six. It supports claim 1.
- **Figure 2 left** of the paper has Q-learning, Perfect, BBI and other selective planners (§3.4 to §3.6). Our figure has only Q-learning, Perfect and BBI, selected by [ADR 1](adr/0001-v1-scope.md). The other planners are not implemented. It supports claims 2 and 3 for BBI only.
- **Appendix C** (Figure 7) has the γ = 0.85 control. Our γ = 0.85 figures are linked [below](#results-γ--085).

The [review](review.md#claims-checked) read the paper's figures as: BBI above Q-learning during learning and equal at the end, Expect and Sample failing. Our curves have this shape, and Perfect rises first. This report adds no pixel-level comparison with the paper.

### Claim verdicts

Steps of the protocol: all 50 seeds are complete for every variant, so no claim is limited by missing data. The **baseline check passes**: F(Q) = 1.512 is in 1.40 to 1.70, and A(Q) = 0.564 is in 0.51 to 0.63.

**Claim 1: unselective planning performs poorly. Reproduced.** A variant fails when the upper limits of F(v) − ½ F(Q) and of A(v) − ½ A(Q) are both below 0. All four fail.

| Variant | F(v) − ½ F(Q) | Upper | A(v) − ½ A(Q) | Upper | Fails |
|---|---|---|---|---|---|
| Expect (h = 2) | −0.756 | −0.715 | −0.282 | −0.267 | yes |
| Expect (h = 5) | −0.756 | −0.715 | −0.282 | −0.267 | yes |
| Sample (h = 2) | −0.667 | −0.625 | −0.189 | −0.172 | yes |
| Sample (h = 5) | −0.756 | −0.715 | −0.282 | −0.267 | yes |

**Claim 2: BBI recovers from this failure. Reproduced.** All three conditions hold.

| Condition | Value | 95% interval | Boundary | Holds |
|---|---|---|---|---|
| Expect (h = 5) fails | as in claim 1 | | | yes |
| Better than unselective: F(B) − F(E5) − ½ F(Q) | 0.808 | 0.764 to 0.851 | lower above 0 | yes |
| No worse than Q-learning: F(B) − F(Q) | 0.052 | −0.003 to 0.106 | lower above −0.15 | yes |

BBI and Q-learning have equal final returns within the error, as in the harness (1.56 ± 0.03 and 1.55 ± 0.03). The protocol does not require a higher final mean.

**Claim 3: BBI learns faster than Q-learning. Reproduced.** The claim compares whole curves through the area. A(B) − A(Q) = 0.723 ± 0.016, 95% interval 0.692 to 0.754, paired by seed. The lower limit is above 0.35. The harness gives 0.73 ± 0.01.

### Reported without a verdict

- **First episode where the mean curve reaches 0.775**, half of the harness final value of Q-learning: BBI at episode 154 (step 77,000), Q-learning at 430 (step 215,000). Perfect is already above it in the first window, episode 100 (step 50,000).
- **Perfect against Q-learning**: F(P) − F(Q) = 0.278 (0.219 to 0.336), A(P) − A(Q) = 1.067 (1.036 to 1.098). Perfect also ends above BBI, as in the harness.
- **h = 2 against h = 5.** The paper says h = 2 is slightly better. For Sample, F differs by 0.089 (0.064 to 0.114) and A by 0.093 (0.083 to 0.103), so h = 2 is better. For Expect both are exactly 0 in every trial: no difference.
- **Share of left actions in the final 100 evaluations**, from `trials.csv`: Expect (h = 2 and 5) and Sample (h = 5) 1.000, Sample (h = 2) 0.933, Q-learning 0.078, BBI 0.030, Perfect 0.002. The failing planners go only left, which gives a return of 0.

## Results, γ = 0.85

All configurations: F = 0.000 ± 0.000 over 50 trials. A is 0 for four variants and between −0.00007 and 0 for Perfect, Sample (h = 5) and BBI, from a single episode each (below).

**Claim 4: with γ = 0.85 the agents only go left. Reproduced.** A trial passes when L = 50,000: every action of the final 100 evaluations is left. All 350 trials pass, including all 50 of BBI.

| Variant | Complete | Passing | With a right action, final 100 | Left share, final 100 | Left actions, all 600 evaluations | Episodes with a right action, all 600 |
|---|---|---|---|---|---|---|
| Q-learning | 50 | 50 | 0 | 1.000 | 15,000,000 of 15,000,000 | 0 |
| Perfect | 50 | 50 | 0 | 1.000 | 14,999,889 of 15,000,000 | 1 |
| Expect (h = 2) | 50 | 50 | 0 | 1.000 | 15,000,000 of 15,000,000 | 0 |
| Expect (h = 5) | 50 | 50 | 0 | 1.000 | 15,000,000 of 15,000,000 | 0 |
| Sample (h = 2) | 50 | 50 | 0 | 1.000 | 15,000,000 of 15,000,000 | 0 |
| Sample (h = 5) | 50 | 50 | 0 | 1.000 | 14,999,889 of 15,000,000 | 1 |
| BBI | 50 | 50 | 0 | 1.000 | 14,999,889 of 15,000,000 | 1 |

**Right actions outside the final 100.** Three trials took 111 right actions (389 left of 500) in evaluation episode 1, after one training episode: `0.85/perfect/48`, `0.85/sampling_h5/21` and `0.85/bbi/17`. From episode 2 on they took only left actions. The rule counts the final 100 evaluations, so they pass. The harness had no right action in any of 600 evaluations, so this is unexpected. Its cause was not investigated. It does not bear on Appendix C, which is about what the agents learn, but a reading of "never go right" over every evaluation would count 347 of 350 trials. That reading is not the protocol's and does not change the verdict.

The γ = 0.85 curves are flat at 0 from step 50,500. At step 50,000 the first window still holds evaluation episode 1, so Perfect, Sample (h = 5) and BBI are between −0.0004 and −0.0002 there: [Figure 1 right, γ = 0.85](results/v1.0.0/figure1_right_gamma0.85.png) and [Figure 2 left, γ = 0.85](results/v1.0.0/figure2_left_gamma0.85.png).

This control does not separate the agents: Q-learning also goes left. It shows that BBI, with τ = 10, does not overestimate the value of going right at this discount, as Appendix C says.

## Deviations

### From the paper (Table 1, Appendix H, and §3.2)

| Item | Paper | Here | Why | Claims affected |
|---|---|---|---|---|
| Q-learning α, γ = 0.9 | 0.5 (Table 1, arXiv v1 and RLJ PDFs) | 0.05 | The authors' `bin/gor.params:59` has 0.05. 0.5 is not in the grid of Appendix B. In the harness 0.05 ends at 1.55, as in Figure 1, and 0.5 at 0.52 ([F19](review.md#f19-q-learning-step-size)). Chosen before any trial ran | 1, 2, 3 (through the baseline) |
| Number of trials | 50 (§3.2) | 50, seeds 11 to 60 | No deviation from the paper. The Gin files in `configs/` still have `n_seeds = 100` ([F21](review.md#f21-trials)), but the trials come from the matrix, not from these files | None |
| Parameter sweep (Appendix B) | Grid over α and τ, 10 trials per point | Not rerun: the selected values are used | Deferred by [ADR 1](adr/0001-v1-scope.md). We do not test whether these values are best for this code | All |
| Random streams | C++ generator of the authors | NumPy, Python | Same seed numbers do not mean the same trials | All, through noise only |
| Implementation details | See [the algorithm guide](algorithm.md#differences-from-the-paper) | Ties in the first action set as the authors, γ^i in the target bound, 0 for entered lights in the expectation model (same table state as 1/3) | Where the paper and the authors' code disagree, the [review](review.md#where-the-paper-and-the-authors-code-disagree) decides | Unknown; the harness values agree within the marks |

Every other value of Table 1 for these seven agents, and every value of Table 7, is used as printed.

### From the protocol

None. Protocol 1.0.0 is unchanged since its freeze (`f2d4008`). There was no correction, no post hoc change and no rerun. The analysis used the rules as frozen.

## Limitations

- **Comparison with the paper is by eye.** The authors did not publish result files. The numerical references come from the comparison harness, which reuses the authors' classes in our own loop. It is not the authors' complete program.
- **The boundaries are our judgment.** The paper gives no number for "fail" or "faster". The protocol fixed ½ of Q-learning, 0.35 and 0.15 before the data existed, from the harness and the reasons in the [protocol](experiments.md#reason-for-each-boundary). Other boundaries could give other verdicts. The closest margins here: −0.172 against 0 (claim 1, Sample h = 2 area), −0.003 against −0.15 (claim 2), 0.692 against 0.35 (claim 3).
- **Parameters were not tuned for this code.** They come from the paper and the authors. One of them (Q-learning α) follows the authors against the paper.
- **Partial figures.** Only three curves of Figure 2 left. The rest of Figure 2, Go-Right-10, learned models, the other uncertainty measures (1SPV, 1SPR, MCTV, MCTR) and Acrobot are out of scope. This report makes no claim about them.
- **One run, one host.** Each discount ran once, on an Apple M4 Pro with Python 3.13.7. The [release verification](results/release-verification.md) regenerated the evidence from a clean checkout, on the same host.
- **The γ = 0.85 control is weak.** Every agent passes, so it cannot rank them. Three first-episode right actions are unexplained.
- **Results known before the freeze.** The protocol lists them ([Known before version 1.0.0](experiments.md#known-before-version-100)), and that list is incomplete.

## Reproduce and verify

Every number and figure comes from `src/analyze.py` ([analysis guide](analysis.md)) at `797ef2e`, run on the 14 batches above. `src/` is identical at `fbaf4cb` and `797ef2e`. With `$BBI_ARTIFACTS` set to the staging root:

```bash
uv sync --locked
uv run --no-sync python src/analyze.py \
  "$BBI_ARTIFACTS"/v1.0.0/gamma-0.9/batches/0.9/*/*/ \
  "$BBI_ARTIFACTS"/v1.0.0/gamma-0.85/batches/0.85/*/*/ \
  --revision fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa --out analysis/
(cd analysis && shasum -a 256 -c ../docs/results/v1.0.0/analysis-outputs.sha256)
```

Two runs of this command, with the batches in different orders, gave byte-identical outputs. To retrain, follow the commands in the batch records, then validate as in [validation](validation.md) and [reproduction](reproduction.md).

[`docs/results/v1.0.0/`](results/v1.0.0/) keeps the small outputs in Git: the four figures, `summary.json` (every contrast and outcome) and `metrics.csv`. `analysis-outputs.sha256` has the SHA-256 of all 14 outputs, including `curves.csv`, `trials.csv`, `right_actions.csv`, `validation.json` and the PDF figures, which are not committed.

### Verification of this report

- Every value in the tables was taken from `summary.json` and `metrics.csv` of the run above, or from `trials.csv` for the left-action shares at γ = 0.9.
- An independent script recomputed F, A and L from the raw `records.jsonl` of the 700 trials. It agrees with `metrics.csv` (28 rows), `trials.csv` (700 trials) and every plotted point of `curves.csv` (14 curves × 501 windows) to 10⁻⁹, and gives the same claim contrasts and γ = 0.85 counts.
- The γ = 0.85 counts also agree with `left-actions-and-returns.json` of the [γ = 0.85 run record](results/gamma-085.md).

## Where each number comes from

| Numbers | Run IDs | Generator output |
|---|---|---|
| F, A, SE and intervals of each configuration | The 14 batches above | `metrics.csv`, `summary.json` → `configurations` |
| Baseline check, claims 1 to 3 | The 7 γ = 0.9 batches | `summary.json` → `claims.baseline_check`, `claim_1` to `claim_3` |
| Harness differences, Perfect − Q, h = 2 − h = 5, first episode at 0.775 | The 7 γ = 0.9 batches | `summary.json` → `reported` |
| Claim 4 and the left counts | The 7 γ = 0.85 batches | `summary.json` → `claims.claim_4`, `right_actions.csv` |
| Left shares at γ = 0.9 | The 7 γ = 0.9 batches | `trials.csv` → `final_left_actions` |
| Curves and figures | The 14 batches above | `curves.csv`, `figure*_gamma*.png` |
| Harness values | None: [comparison harness](review.md#comparison-harness) | [Protocol](experiments.md#reference-values-from-the-harness), [review](review.md#reference-values-for-the-report) |
