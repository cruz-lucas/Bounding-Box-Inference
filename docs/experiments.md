# Go-Right reproduction protocol

Protocol version: **1.0.0** (2026-12-31)

This file fixes the trials, the measurements and the decision rules of the Go-Right reproduction before anyone examines its data. The trials are in [`configs/experiment_matrix.json`](../configs/experiment_matrix.json), and `load_trials()` in [`src/bbi/protocol.py`](../src/bbi/protocol.py) expands them. The report applies these rules as they are. A negative result is valid evidence.

## Scope

[ADR 1](adr/0001-v1-scope.md) defines what is included, deferred and separate. This protocol covers two-light Go-Right with the status indicator: Figure 1 right, the Q-learning, Perfect and BBI curves of Figure 2 left, and the control with a discount of 0.85 (Appendix C) from [the paper](https://arxiv.org/html/2406.16006v1).

The result can support or contradict the four claims below. It cannot show that the complete paper, or all of Figure 2, is reproduced.

The Gin files in `configs/` stay as quick experiments. They use 100 seeds from 0 and only γ = 0.9. Their runs are not trials of this protocol, even if a record has the same `trial_id`.

## Trials

A trial is one (discount, variant, seed), the `trial_id` of the [experiment records](experiment_records.md). There are 2 discounts × 7 variants × 50 seeds = **700 trials**, 350 for each discount.

| Variant | Agent in the paper | Horizon h | α, γ = 0.9 | α, γ = 0.85 |
|---|---|---|---|---|
| `q_learning` | Q-learning | 1 | 0.05 | 0.2 |
| `perfect` | Perfect | 5 | 0.1 | 0.2 |
| `expectation_h2` | Expect (h = 2) | 2 | 0.1 | 0.2 |
| `expectation_h5` | Expect (h = 5) | 5 | 0.2 | 0.2 |
| `sampling_h2` | Sample (h = 2) | 2 | 0.2 | 0.2 |
| `sampling_h5` | Sample (h = 5) | 5 | 0.2 | 0.2 |
| `bbi` | BBI | 5 | 0.1, τ = 1 | 0.2, τ = 10 |

- **Horizon**: h counts the real transition, so h = 1 has no planning.
- **τ**: only BBI uses it. The matrix gives 1 to the other variants, because the agent needs a positive value.
- **Seeds**: 11 to 60. The authors use the same numbers for their final runs, after a sweep with other seeds. Our random streams differ from theirs, so equal seed numbers do not mean equal trials.
- **Length**: 600 episodes. Each one has 500 training steps with uniform-random actions, then 500 evaluation steps with the greedy policy and no updates. One trial has 300,000 training steps and 300,000 evaluation steps.
- **Resets**: a reset is not a transition. No update joins the last state of an episode to the first state of the next one.

### Cost pilots

Before the final runs, one full-length pilot of each of the 14 configurations measures time and disk use. A pilot is not a trial of this protocol: it uses a seed outside 11 to 60, it never enters the analysis, and it supports no conclusion about learning. It does show results of our code, so it runs after the start of the [freeze](#the-freeze).

### Source of the parameters

The values are the selected ones in Tables 1 and 7 of the paper and in the authors' [`bin/gor.params`](https://github.com/LACE-Lab/bounding-box/blob/6cdce2656bc595c069f67783e48022b7d9de1d5f/bin/gor.params).

- **One value differs from the paper.** Table 1 gives Q-learning α = 0.5 for γ = 0.9. We use 0.05, from line 59 of `bin/gor.params`. The value 0.5 is not in the grid of Appendix B (0.01, 0.05, 0.1, 0.2). In the comparison harness 0.05 ends at 1.55, as in Figure 1, and 0.5 ends at 0.52 ([F19](review.md#f19-q-learning-step-size)).
- **The sweep was not rerun.** Appendix B selects α and τ with 10 trials for each point of a grid. v1.0.0 defers this sweep and takes its published result. We therefore do not test whether these values are the best ones for this code.

## Evidence

Keep these four sources apart in every table and figure:

| Source | What it is | What it is not |
|---|---|---|
| Paper | Figures and tables. We compare its curves by eye | Raw data. The authors did not publish their result files |
| Authors' code | C++ program and parameter files at `6cdce26` | A program that we ran in full |
| Comparison harness | [`authors.cpp`](review_examples/authors.cpp) from the [review](review.md). We ran the authors' agent, model and environment classes in our own version of their main loop | Published data, or a run of the authors' program |
| Our trials | The 700 trials of this protocol | |

### Reference values from the harness

γ = 0.9, 50 trials, mean ± standard error. The [review](review.md#reference-values-for-the-report) already had the final-100 values. The areas were computed for this protocol.

| Variant | Final-100 mean | Area under the curve |
|---|---|---|
| `perfect` | 1.75 ± 0.03 | 1.63 ± 0.01 |
| `bbi` | 1.56 ± 0.03 | 1.30 ± 0.01 |
| `q_learning` | 1.55 ± 0.03 | 0.57 ± 0.01 |
| `sampling_h2` | 0.10 ± 0.01 | 0.09 ± 0.01 |
| `sampling_h5`, `expectation_h2`, `expectation_h5` | 0.00 ± 0.00 | 0.00 ± 0.00 |

- The area of BBI minus the area of Q-learning is 0.73 ± 0.01, paired by seed.
- With γ = 0.85, all 350 trials took only left actions in all 600 evaluations.

To repeat the areas, build the harness as in the [review](review.md#examples), but compile this copy, which prints each evaluation return:

```bash
sed 's|if (eval && ep >= 500) total += ret/100;|if (eval) cout << ret << " ";|' \
  docs/review_examples/authors.cpp > "$A/curves.cpp"   # compile it to "$A/curves"
# planner alpha tau horizon discount seed. Prints the mean area of BBI
for s in $(seq 11 60); do echo "train ITR 0.1 1 5 0.9 $s"; done | "$A/curves" |
  awk '{for (i = 1; i <= 600; i++) t += $i} END {print t / 600 / NR}'
```

### Known before version 1.0.0

These results of this repository existed before version 1.0.0. The boundaries do not use them: they come from the harness and from the reasons [below](#reason-for-each-boundary).

| Result | Content |
|---|---|
| `explore.ipynb` at `8f19147` (2024-09-27) and `8d2beeb` (2024-10-08) | Only Q-learning: learned Q-values, and at `8d2beeb` the mean curve of 20 runs over 300,000 steps |
| `explore.ipynb` at `a839903` (2024-12-16) | One figure with the seven variants, and three with learned models, over 300,000 steps. The configurations of that commit have γ = 0.9 and 600 episodes. BBI rises before Q-learning, and Expect and Sample stay near 0. The area of BBI is about 0.3 above the area of Q-learning, read from the image. This is close to the boundary of claim 3, 0.35, and below it. Q-learning is below both ranges of the [baseline check](#baseline-check), with about 1.27 in the last 100 episodes (range from 1.40) and about 0.43 in area (range from 0.51), so claims 1 to 3 could not be "reproduced" with such data |
| [F20](review.md#f20-effect-on-learning) | 3 seeds of BBI for 250 episodes |
| Other full-length runs | They existed, but the access to their W&B data is lost. Their number, dates, settings and results are not known, so this list is incomplete |

The code was rewritten after 2024, first in `6f086ee`, so the results of 2024 are not evidence for the current code.

## Measurements

G(v, s, e) is `eval/discounted_return` of variant v, seed s and evaluation episode e = 1 to 600: the sum of γᵗ rₜ for t = 0 to 499.

| Name | Definition | Use |
|---|---|---|
| Final-100 mean, F(v, s) | Mean of G for episodes 501 to 600 | Final performance |
| Area under the curve, A(v, s) | Mean of G for episodes 1 to 600. This is the area under the unsmoothed curve, divided by its length, so its unit is one return | Learning speed |
| Trailing mean, T(v, s, e) | Mean of G for episodes e − 99 to e. It starts at e = 100, without shorter windows | Curves |
| Left count, L(v, s) | Number of left actions in evaluation episodes 501 to 600, out of 50,000 | Low-discount control |

**Alignment of the curves**: evaluation episode e is plotted at training step 500 × e. Each trial has 501 full windows of the trailing mean, from step 50,000 (e = 100) to step 300,000 (e = 600).

**Uncertainty**

- The trial is the unit. First compute one number for each trial, then compare trials. The 100 episodes of a window share one table, so they are not 100 samples.
- Standard error: SE = sd / √n, where sd is the standard deviation across trials with n − 1, and n is the number of trials: 50, or less if some are missing.
- 95% interval: mean ± t × SE, where t is the 97.5% quantile of Student's t with n − 1 degrees of freedom: 2.010 for n = 50 and 2.015 for n = 45. If all values are equal, the interval is that single value.
- Compare two variants with the difference in each seed, then the mean and interval of these differences. In both variants the same seed gives the same evaluation start states. The interval stays valid if the correlation is weak.
- Curves show the mean and SE of T(v, s, e) across trials at each e, as in the paper. The SE bands are for display and decide nothing.
- The intervals are not corrected for multiple comparisons. "Reproduced" needs all its conditions at the same time, so more conditions make it harder and not easier.

## Decision rules

Each claim gets exactly one outcome: **reproduced**, **partially reproduced**, **not reproduced** or **no verdict**. There is no combined outcome. The data come from [the matrix run that decides](#the-matrix-run-that-decides).

- Q, E5, P and B are Q-learning, Expect (h = 5), Perfect and BBI.
- "Lower" and "upper" are the limits of the 95% interval of the mean over seeds.
- Compare values before rounding. "Above" and "below" do not include the boundary.

### Steps for claims 1 to 3

1. **Seeds.** Use the seeds for which all variants of the claim have a complete trial. With fewer than **45** of these seeds, the outcome is "no verdict, insufficient data". Stop here.
2. **Table.** Apply the table of the claim to these seeds.
3. **Limit.** "Reproduced" becomes "partially reproduced" if the baseline check fails, or if a trial of a variant of the claim is missing. Other outcomes do not change. The report says why.

Claim 4 has its own table, which includes missing trials. It does not use these steps.

### Baseline check

Claims 1 to 3 measure against the final return and the area of Q-learning at γ = 0.9. The check passes when both means, over all its complete trials, agree with the harness:

- mean F(Q) from 1.40 to 1.70, limits included (1.55 ± **0.15**)
- mean A(Q) from 0.51 to 0.63, limits included (0.57 ± **0.06**)

### Claim 1: unselective planning performs poorly (γ = 0.9)

Variants: Q-learning, and Expect and Sample with h = 2 and h = 5.

An unselective variant v **fails** when both are true:

- upper of F(v) − ½ F(Q) is below 0
- upper of A(v) − ½ A(Q) is below 0

| Outcome | Rule |
|---|---|
| Reproduced | All four unselective variants fail |
| Partially reproduced | Two or three fail |
| Not reproduced | None or one fails |

### Claim 2: BBI recovers from this failure (γ = 0.9)

Variants: Q-learning, Expect (h = 5) and BBI. BBI uses the same model and horizon as Expect (h = 5).

- **Failure**: Expect (h = 5) fails, by the two conditions of claim 1 on the seeds of claim 2
- **Better than unselective**: lower of F(B) − F(E5) − ½ F(Q) is above 0
- **No worse than Q-learning**: lower of F(B) − F(Q) is above −0.15

| Outcome | Rule |
|---|---|
| Reproduced | All three are true |
| Partially reproduced | "Failure" and "better than unselective" are true, and "no worse than Q-learning" is false |
| Not reproduced | Every other case. If Expect (h = 5) does not fail, there is nothing to recover from |

BBI does not need a higher final mean than Q-learning. The harness values are equal within the error.

### Claim 3: BBI learns faster than Q-learning (γ = 0.9)

Variants: Q-learning and BBI.

| Outcome | Rule |
|---|---|
| Reproduced | Lower of A(B) − A(Q) is above 0.35 |
| Partially reproduced | Lower is above 0, but not above 0.35 |
| Not reproduced | Lower is 0 or less |

### Claim 4: with γ = 0.85 the agents only go left

A complete trial **passes** when L = 50,000: each of the 500 actions in each of the last 100 evaluations is left. Any other complete trial has a right action. A missing trial does neither.

| Outcome | Rule |
|---|---|
| Reproduced | All 350 trials pass |
| Partially reproduced | At least 45 BBI trials pass, but not all 350 trials |
| Not reproduced | At least 6 BBI trials have a right action |
| No verdict, insufficient data | Fewer than 45 BBI trials pass, and fewer than 6 have a right action. The missing BBI trials could decide it either way |

BBI is the point of this control: Appendix C asks if BBI overestimates the value of going right. The other variants only separate the first two rows, even if all their 300 trials have a right action or are missing. The report gives the counts for each variant.

The evidence is the direct count of left actions in each evaluation, `eval/left_actions`. A return of 0 is not enough, because the discount hides late actions: from t = 33, one right action changes the return by less than 0.0055, the lower limit of the axis in Figure 7. Left at position 0 does not move the agent, and it counts as left.

### Reason for each boundary

No boundary uses a result of our code.

| Boundary | Reason |
|---|---|
| 0.15 for F, baseline and "no worse" | About 10% of the return of Q-learning, and about 3 standard errors of the difference between two independent sets of 50 trials (0.034 × √2 = 0.048). A correct copy leaves the range of F in about 0.2% of cases |
| 0.06 for A, baseline | The same 3 standard errors for the area (3 × 0.015 × √2 = 0.064). Claims 1 to 3 also use the area, and F alone does not protect it: in the harness, Q-learning with α = 0.04 or 0.1 keeps F in its range (1.40 and 1.49), but A is 0.33 and 1.00. A correct copy fails at least one of the two ranges in about 0.6% of cases |
| ½ F(Q) and ½ A(Q) | An agent that only goes left gets 0. Half is the midpoint: below it, the variant is closer to learning nothing than to Q-learning. The paper gives no number for "fail". Both measures are needed, so that a variant that learns and then collapses does not count as a failure from the start |
| 0.35 | About half of the harness difference of 0.73: closer to the reference effect than to no effect. It equals a start about 135 episodes earlier (0.35 × 600 / 1.55). A late advantage cannot reach it: with BBI at 1.75 and Q-learning at 0, the last 100 episodes add only 0.29 |
| Two of four variants | A judgment: at least half of the claim holds |
| 50 of 50 trials that only go left | The paper says that the agents never go right. With the full state, the best possible return from each start state is 0 (exact calculation by value iteration), so a right action is always an error |
| 45 BBI trials that pass, or 6 with a right action | A judgment: isolated errors contradict "never", but not the main point. With 45 of 50, at least 80% of seeds pass (exact one-sided 95% limit). With 6 right-going trials, 45 can no longer pass |
| 45 shared seeds | A judgment: at most 10% can be missing. The interval is then only about 6% wider than with 50 seeds. More missing trials point to a defect, and the seeds that remain may not represent all 50 |

As a check of the rules themselves, the harness data give "reproduced" for all four claims. The baseline check passes by construction, because its ranges come from the same data. The closest limits are far from the boundaries: −0.17 against 0 in claim 1, −0.03 against −0.15 in claim 2 and 0.70 against 0.35 in claim 3.

### Reported without a verdict

- F and A of all 14 configurations with SE, and all learning curves.
- F and A minus the harness value for each variant at γ = 0.9. Mark a difference above 0.15 in F or 0.06 in A.
- Perfect against Q-learning: the interval of F(P) − F(Q) and A(P) − A(Q).
- h = 2 against h = 5 for Expect and Sample. The paper says that h = 2 is slightly better.
- The first episode where the mean curve of Q-learning, Perfect and BBI reaches 0.775, half of the final value of Q-learning in the harness.
- With γ = 0.85: F, the number of passing trials for each variant, the share of left actions, and each episode with a right action.

## Freeze, matrix runs and deviations

After the start of the freeze, nobody can choose the trials, the rules or the matrix run that decides.

### The freeze

The freeze starts when version 1.0.0 is merged to `main`. From then on:

- **Rules**: 1.0.0 is the **deciding version**. It gives the outcomes of every matrix run. Every later change of a trial, measurement, boundary or rule is **post hoc**: its outcomes come after the deciding ones, with this mark.
- **Code**: the code and packages that run a trial change only by [corrections](#errors-and-corrections), or in ways that leave the values of each trial identical. The settings come from the matrix of version 1.0.0.

Cost pilots, the quick experiments and every other run outside a matrix run decide nothing.

### Matrix runs

A **matrix run** is one run of all 700 trials after the start of the freeze, on one Git revision without local changes and one `uv.lock`. It can have several batches: a batch of the [experiment records](experiment_records.md) is one launch. The two discounts can run at different times.

- **Complete trial**: one of its attempts has an end record with the status `completed`, episodes 1 to 600 once each, 500 training and 500 evaluation steps in each (`train/steps` and `eval/steps`), and finite values. It stays in, however unusual its values are.
- **Failed attempt**: any other attempt, for example after a crash or a power cut. Run the trial again with the same seed, code and settings, never with another seed. The program is deterministic, so a new attempt cannot give a better value. The report lists every attempt.
- **Missing trial**: a trial that failed twice at the same point, while a search found no cause. The report says how the cause was searched. Once a cause is known, the trial is not missing, and the rules for [errors](#errors-and-corrections) apply. The manifest of a batch cannot declare a missing trial, so the [validation rules](validation.md#missing-trials) define the record that does. The validator and the analysis reject missing trials without this record.

### Errors and corrections

An **error** is anything in the code, the settings, the packages or the way the trials ran that stops a trial, or that differs from this protocol or from the algorithm and environment of the paper. Where the paper and the authors' code disagree, [`review.md`](review.md#where-the-paper-and-the-authors-code-disagree) and the [differences from the paper](algorithm.md#differences-from-the-paper), which include F5, are the reference. An unexpected result is not an error: the evidence must not depend on results, for example a failing test.

- A cause outside the program that stops trials but changes no value, such as a full disk, too little memory or a power cut, is not an error. Run the stopped trials again in the same matrix run. This holds only if the report shows the cause, and the trials then finish with the same code, packages and trial settings.
- An error that can change a value or stop a trial must be corrected, whenever it is found. The **correction** changes nothing else, so it brings no other update of code or packages.
- After a correction, a new matrix run replaces one that has started, even if the error affects one trial. Nothing else starts another matrix run.
- An error in the analysis, such as a wrong standard error, changes no trial. Compute the outcomes again from the same matrix run, and report both. The corrected outcomes count.

### The matrix run that decides

**The last matrix run decides**, when each of its trials is complete or missing and no error in it still needs a correction. Until then, every claim has "no verdict".

The report shows the outcomes of every matrix run that started, also if it was replaced or never finished. There, unfinished trials count as missing.

### Deviations

The report has a table with each correction and each difference from this protocol: what changed, when, why, which claims it affects, and which results of our code were known then. It also lists the known differences from the paper: the Q-learning step size, the sweep that was not rerun, and the random streams.

## Changes to this protocol

The version is in this file and in `protocol_version` of the matrix, and a test compares them. It is not the version of the software release.

| Change | Example | New version |
|---|---|---|
| Trial, measurement, boundary or rule | Another α, or 0.35 becomes 0.3 | Major |
| New analysis without effect on a verdict | One more table | Minor |
| Wording that cannot change an outcome | A clearer sentence | Patch |

Each change adds a row, with the results of our code that were known.

| Version | Date | Change | Reason | Our results known |
|---|---|---|---|---|
| 1.0.0 | 2026-12-31 | First version | | The [list above](#known-before-version-100), which is incomplete |
