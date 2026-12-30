# 2. Isolate experiment outputs and identify each attempt

Status: accepted

## Context

Training appended to `logs/<run_group>.jsonl`. A repeated launch wrote to the same file, so one file could mix source revisions and attempts, and nothing in it told them apart. A row had no sign that its seed failed or stopped early.

Validation, resumption and plotting need stable identities. The shared filesystem favors a small number of files.

## Decision

- Identify each batch, trial and attempt explicitly. A batch is one launch. A trial is a cell of the experiment matrix: discount, variant and seed. An attempt is one execution of a trial.
- Give each batch its own directory with two files, whatever the number of seeds: a versioned manifest with the resolved provenance, and one JSONL file with the records of every attempt.
- Take completion only from a record that an attempt writes last. A killed process runs no cleanup code, so the absence of this record means that the attempt is not complete.
- Keep local paths, user names, URLs and error messages out of these files.
- Keep MLflow as a tracking view. The files of the batch are the reference.

[Experiment records](../experiment_records.md) has the schema.

## Consequences

- Consumers select a specific batch and its completed attempts. They cannot read everything under one name.
- Logs from before this decision, `logs/<run_group>.jsonl`, have no manifest. They need explicit handling and cannot enter the release silently.
- Workers of one batch append to the same file, so they must run on one machine. A launch on another machine is another batch.
- A change that breaks consumers needs a new `schema_version`.
