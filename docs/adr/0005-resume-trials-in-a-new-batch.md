# 5. Resume incomplete trials in a new batch

Status: accepted

## Context

Each discount has 350 trials. A worker failure, a kill or a power cut must cost only the trials that it stopped, and the protocol runs a stopped trial again with the same seed, code and settings. [ADR 2](0002-isolate-experiment-outputs.md) makes a batch one launch, and [ADR 4](0004-define-a-valid-trial.md) makes the validator the only definition of a valid trial.

## Decision

- `src/resume.py` reads the given batches and the batches linked to them, runs the validator on them in example mode for their configuration, and runs again each trial that is `missing`, with its seed and the settings of the latest manifest. It is opt-in.
- Any other validator issue, or another revision, lockfile, Python or package set in this process, or local changes, stops the resume. Running a trial again does not remove these issues.
- The trials run in a new batch, next to the latest batch. Its manifest lists the batches it resumes in `resumes`. Existing batches are never written, so successful outputs cannot be overwritten and failed attempts stay as history.
- The `resumes` links let a resume find every batch of the trials from any one of them, so a second resume schedules no work.
- An exclusive, non-blocking `flock` on each directory of the batches covers the plan and the run. A competing resume stops instead of running the same trials.
- Attempts restart from the first episode. There are no checkpoints.

## Consequences

- `resumes` is a new manifest field. It does not change the reading of older fields, so `schema_version` stays 1. Batches without it count as batches that resume nothing.
- Recovery only works for configurations of the protocol matrix, because the validator only knows these.
- The lock protects only resumes on one machine. A launch that still runs is not locked: resuming its batch can run its trials twice, and the validator then reports a duplicate.
- A dirty working tree cannot resume, as it cannot produce valid data.
