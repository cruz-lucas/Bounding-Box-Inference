# 1. Define v1.0.0 as a hand-coded Go-Right reproduction

Status: accepted, 2026-12-29

## Context

The README claimed learned models and reproduced results. The implementation supports only hand-coded models. The [review](../review.md) and the [tests](../../tests/) establish specific properties of the algorithms. The full experimental evidence is still pending.

The paper is [Talvitie et al. (2024)](https://arxiv.org/abs/2406.16006). Its authors' code is [LACE-Lab/bounding-box](https://github.com/LACE-Lab/bounding-box).

## Decision

v1.0.0 reproduces Go-Right with two lights and with the status indicator. It covers:

- Figure 1, right.
- The comparison of Q-learning, Perfect and BBI from Figure 2, left.
- The corresponding control with the lower discount, from Appendix C.

There are seven configurations: Q-learning, Perfect, Expectation at h = 2 and h = 5, Sampling at h = 2 and h = 5, and BBI.

The evidence is 700 trials: 7 configurations × 2 discounts (0.9 and 0.85) × 50 seeds (11 to 60). They are planned and have not been run. When this decision was made, `configs/` had 100 seeds from 0 and only the discount 0.9.

### Parameter sources

- The parameters are the selected values from the paper and from the authors' [`bin/gor.params`](https://github.com/LACE-Lab/bounding-box/blob/6cdce2656bc595c069f67783e48022b7d9de1d5f/bin/gor.params).
- Q-learning at discount 0.9 uses the authors' step size of 0.05 in place of the 0.5 in Table 1. Finding [F19](../review.md#f19-q-learning-step-size) explains why.
- The parameter selection of Appendix B was not rerun.

### Definition of done

- The algorithms are tested.
- The protocol is frozen.
- The 700 trials are validated.
- A report gives the result for each claim.
- The figures can be regenerated.
- The data is accessible and has checksums.
- The setup is reproducible.
- An independent verification from a clean checkout passes.
- The limitations are documented.
- The release is tagged and citable.

The evidence may contradict a claim of the paper. The report then says so.

## Consequences

- v1.0.0 does not claim to reproduce the complete paper or all of Figure 2.
- Runs without the status indicator stay explicitly separate from the reproduction.
- These parts are deferred, with no implementation cards in v1.0.0: Go-Right-10, 1SPV, 1SPR, MCTV, MCTR, the parameter sweep, learned models and Acrobot.
