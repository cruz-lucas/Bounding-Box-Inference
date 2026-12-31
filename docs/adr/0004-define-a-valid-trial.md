# 4. Define a valid trial and validate before analysis

Status: accepted

## Context

Duplicated attempts, truncated logs, partial seeds and runs of other settings can bias every curve without an error. The protocol defines a complete trial and a missing trial, and leaves the record that declares a missing trial to BBI-22. Resumption and analysis must use the same definition, so they need one place that applies it, and a result that both can read.

## Decision

- A read-only validator, `src/validate.py`, checks a selection of the matrix against a set of batches. It is the only definition of a valid trial: exactly one completed attempt in the given batches, with episodes 1 to 600 once each, 500 training and 500 evaluation steps, finite metrics, the settings of the matrix and the same clean provenance as every other batch. [Validation](../validation.md) lists every rule.
- The result depends only on the set of records, not on their order. Every defect has one of nine classes, and any issue makes the data invalid. The exit status is not zero then.
- A completed attempt with a defect makes its trial invalid. It does not count as a failed attempt, because the program writes `completed` only after all episodes. Failed and interrupted attempts are kept as history and are not an error.
- The incomplete last line of a records file is ignored: it can only be the last record of an attempt that is not complete. An incomplete line elsewhere is an error.
- A JSON file, given with `--missing`, declares missing trials. A declaration names two or more failed attempts at the same point and describes the search for a cause.
- The report is a versioned JSON object (`report_version` 1), with one entry for each expected trial: its status, the attempt to analyse and its failed attempts.
- A short-example mode accepts shorter runs, with `mode` = `example` in the report. Consumers accept only `full`.

## Consequences

- The analysis (BBI-6, BBI-26) reads only the attempts that a valid full report names. It does not select attempts itself.
- The batches of one validation must share revision, lockfile and packages. A matrix run on two machines with different package sets is not valid.
- A batch with an unreadable line in the middle makes all its trials invalid. It can be left out of the validation, with the reason in the report, and its trials run again.
- Development runs on a dirty working tree fail validation, also in example mode.
- A change to these rules or to the report fields that breaks consumers needs a new `report_version`.
