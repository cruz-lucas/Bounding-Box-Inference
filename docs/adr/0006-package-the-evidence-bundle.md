# 6. Package the evidence in one checked bundle under CC BY 4.0

Status: accepted

## Context

The matrix run of protocol 1.0.0 has 700 trials and 420 million environment steps. Readers must be able to audit the trials and make the figures again without training. The staging directories of the run also hold MLflow data and console logs with host paths and the user name ([gamma 0.9](../results/gamma-090.md#locate-the-data-bbi-30)). Once the bundle is public, its layout, its format and its license cannot change without a new version, and every citation depends on them.

## Decision

- One bundle for both discounts, `bbi-evidence-<version>`: a directory and a gzip tar archive of it. The layout is in [Reproduction](../reproduction.md#bundle-layout). `identity.json` has `bundle_format` 1.
- It holds the batches, validation reports, attempt and retry history, durations, resolved configs, protocol, lockfile, analysis outputs and the identity of the training and of the analysis. It leaves out `mlruns/` and `console/`: the batch files are the reference ([ADR 2](0002-isolate-experiment-outputs.md)).
- `src/bundle.py build` copies only files whose digest matches the staged `SHA256SUMS`, runs the analysis on the copies, refuses any credential, e-mail address, home path, user name or host name, and then writes a new `SHA256SUMS` of every file in the format of `shasum -a 256`.
- `src/bundle.py verify` rejects a bundle with a modified, missing or unlisted file. `shasum -a 256 -c` is the check without this repository, and it does not see unlisted files.
- The archive has sorted entries and no times, owners or host names, so the same files give the same archive.
- The data and the analysis outputs are under CC BY 4.0. The files that come from the repository keep its MIT license.

## Consequences

- Readers need only `tar` and `shasum` to check the bundle, and the repository at the analysis revision with `uv sync --locked` to make the outputs again.
- MLflow data and the console logs stay on the run host. Nothing in the bundle needs them.
- A build with local changes is marked `analysis.dirty` with the changed paths. A release bundle must come from a clean checkout.
- Reusers of the data must credit the source. A change of license or layout needs a new bundle version.
