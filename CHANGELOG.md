# Changelog

Each version lists the changes that can alter results first. A run is comparable with another only if both used the same planning rules. The `manifest.json` of a batch records the Git commit (`source.revision`) that produced it: see [Experiment records](docs/experiment_records.md).

## [Unreleased]: planned v1.0.0

Changes since `a77f669`, the code compared in the [review](docs/review.md). There is no release, version number or date yet. The package version in `pyproject.toml` is still 0.1.0.

### Scope

[ADR 1](docs/adr/0001-v1-scope.md) defines v1.0.0. It covers two-light Go-Right with the status indicator:

- Figure 1, right.
- The Q-learning, Perfect and BBI curves of Figure 2, left.
- The control with a discount of 0.85, from Appendix C.

The seven agents in scope are the variants `q_learning`, `perfect`, `expectation_h2`, `expectation_h5`, `sampling_h2`, `sampling_h5` and `bbi`. The [protocol](docs/experiments.md) runs them at the discounts 0.9 and 0.85 with seeds 11 to 60: 700 trials. They have not been run.

Out of scope: the configurations without the status indicator (`goright_qlearning_wo_status`, `goright_bbi_wo_status`), Go-Right-10, 1SPV, 1SPR, MCTV, MCTR, the parameter sweep of Appendix B, learned models and Acrobot.

### Changes that alter results

The values in `configs/` did not change. The same file can therefore give a different agent than before.

- **Horizon counting** (BBI-3, #4). The horizon h now counts the real transition, as in section 2.2 of the paper: h targets, 1 real and h − 1 simulated, and h = 1 is Q-learning. Before, `max_horizon = h` gave h + 1 targets. The agents named h = 2 and h = 5 (Perfect, Expect, Sample and BBI) each simulate one step fewer than before ([F1](docs/review.md#f1-number-of-targets)).
- **Temperature** (BBI-3, #4, and BBI-14, #13). BBI now uses the configured softmin temperature τ. Before, training did not pass it, and the softmin always used 1 ([F2](docs/review.md#f2-temperature)). The γ = 0.9 configuration has τ = 1, so this change alone does not alter it. The γ = 0.85 control of the protocol needs τ = 10. A temperature that is not positive now stops the run. The other agents use equal weights, so τ does not affect them.
- **Bounds** (BBI-4, #8). The lower value of a bounding box is now the max over actions of the min over states, as in section 3.7. Before, it was the min over states of the max over actions, which is equal or higher, so the uncertainties were too small ([F3](docs/review.md#f3-lower-value)). The greedy action set now has every action whose upper value reaches the lower value. Before, it had only the best actions of the lowest and the highest state ([F4](docs/review.md#f4-action-set)). This affects `bbi`. The unused second implementation in `bbi/utils/q_utils.py` was removed.
- **Initial ties** (BBI-8, #9). The bounding box now starts with every greedy action of the real next state, as in the authors' code. Before, it started with one tied action drawn at random ([F5](docs/review.md#f5-first-action-set-on-a-tie)). Every state ties at the start of training, so this affects `bbi` mainly early in learning. With this change and the bounds above, the uncertainties match the authors' code in 142 of 142 random updates with that tie ([F18](docs/review.md#f18-complete-update)).
- **Light count** (BBI-9, #11). Training now takes the number of lights of the model from the environment. Before, it counted them from `obs_shape`, which gave one light for the shape `(11, 2, 2)` of the configurations without the status indicator ([F13](docs/review.md#f13-lights-without-the-status-indicator)). Only these two out-of-scope configurations change. The seven agents in scope already had two lights.
- **Sampling bounds** (BBI-16, #12). The bounds of the sampling model now include every light it can draw on entry. No configuration uses them: the sampling agents plan without bounds.

### Fixed

- Every configuration runs (BBI-2, #3). Before, only the two BBI configurations ran ([F10](docs/review.md#f10-configurations)). Q-learning, Perfect, Expect and Sample had no runnable code at `a77f669`.
  - Unselective planning continues from the predicted state, not from the reward ([F9](docs/review.md#f9-unselective-branch)).
  - The perfect model gets the previous status ([F8](docs/review.md#f8-perfect-model)).
  - Q-learning learns from the real target only.
  - Training opens no window, which had limited it to about 4 steps per second ([F11](docs/review.md#f11-window)).
  - A failed seed now fails the command ([F12](docs/review.md#f12-failed-seeds)).
- An unknown uncertainty type stops the agent when it is created (BBI-15, #20).

### Added

- The [review](docs/review.md) against the paper and the authors' code, with runnable examples (BBI-1, #2, and BBI-18, #15).
- Tests of the hand-coded models against section 3.3 and of every reachable Go-Right box (BBI-5, #5, and BBI-17, #10).
- Experiment outputs isolated by launch, with a manifest of the configuration, the source revision and the package versions (BBI-21, #18, [ADR 2](docs/adr/0002-isolate-experiment-outputs.md)).
- Opt-in [recovery](docs/recovery.md) of interrupted batches: `src/resume.py` runs only the incomplete trials again, with their own seeds, in a new batch (BBI-23, [ADR 5](docs/adr/0005-resume-trials-in-a-new-batch.md)).
- The frozen [reproduction protocol](docs/experiments.md), version 1.0.0, and its matrix of 700 trials (BBI-20, #19).
- [Reproduction commands](docs/reproduction.md), `src/reproduce.py`: a short validated example, and a full command that runs a selection of the matrix with a dry run, a worker limit, an output directory and resume (BBI-24).
- An offline [analysis](docs/analysis.md), `src/analyze.py`: learning curves for Figure 1 right, Figure 2 left (Q-learning, Perfect and BBI only) and the γ = 0.85 control, final-100 and area metrics with intervals, and the outcomes of the decision rules, from validated trials only (BBI-26). Matplotlib is now a direct dependency, pinned to 3.10.1, the version already in `uv.lock`.
- An [evidence bundle](docs/reproduction.md#evidence-bundle), `src/bundle.py`: the data of both discounts, identities, protocol, analysis outputs and a SHA-256 inventory that rejects a modified, missing or unlisted file, under CC BY 4.0 (BBI-30, [ADR 6](docs/adr/0006-package-the-evidence-bundle.md)).
- A [worked example](docs/algorithm.md) of bounding-box inference (BBI-29, #17), a contributor guide (BBI-12, #7), CI with tests and Ruff (BBI-11, #6, and BBI-13, #14) and a ruleset for `main` (BBI-19, #21).

### Comparisons with older runs

- **Runs from `a77f669` or earlier** used the old horizon, temperature, bounds and tie rules. Do not pool or compare them with runs of v1.0.0. Only the BBI configurations could run, and they planned one step more.
- **Results of 2024**, such as `explore.ipynb` at `a839903`, come from code that was rewritten in `6f086ee`. They are not evidence for this code ([Known before version 1.0.0](docs/experiments.md#known-before-version-100)).
- **Runs between `a77f669` and this release** each have the rules of their own commit. Compare two runs only if no change above lies between their commits. A run without a `manifest.json`, from before BBI-21, does not record its commit.
- **Runs of the Gin files in `configs/`** use 100 seeds from 0 and only γ = 0.9. They are not trials of the protocol, even with the same `trial_id`.
- **The authors' results.** Our random streams differ from theirs, so equal seed numbers do not give equal trials. Compare distributions over trials, not single seeds.

### How to cite

- **The software.** Cite [`CITATION.cff`](CITATION.cff) with the version you used. Before the v1.0.0 tag, give the Git commit instead. The commit identifies the planning rules above.
- **The method and the task.** Cite the paper: Talvitie et al. (2024), Reinforcement Learning Journal 5:2440–2460, and [arXiv:2406.16006](https://arxiv.org/abs/2406.16006). Its authors did not write this software.
- **The experimental evidence.** Cite the software version, the protocol version (1.0.0) and the `batch_id` of each batch. The report and the data of the 700 trials do not exist yet.
