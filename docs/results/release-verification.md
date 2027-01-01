# Release verification of v1.0.0

Date: 2027-01-01. This records a rehearsal of the documented workflow of version 1.0.0. It ran from a new clone of the candidate and the staged [evidence bundle](evidence-bundle.md). It did not rerun the 700 trials, change a finding or publish a release.

**Outcome: passed, after two corrections.** Every supported workflow works as documented. The hooks of the contribution flow failed on the candidate, and a fix is part of this change. The [deviations](#deviations) list what is left for the release.

## Setup

| Item | Value |
|---|---|
| Candidate | `0b928a4d8c434a9bac289990e61e58a3484263b4`: `main` after PR #32, with the revised README |
| Checkout | `git clone https://github.com/cruz-lucas/Bounding-Box-Inference.git` into a new empty directory. No local changes |
| Starting state | New `UV_CACHE_DIR` and `PRE_COMMIT_HOME`, new `.venv`, no `logs/` or `mlruns/`. Only the public README, CONTRIBUTING and `docs/`. No tracker, credentials or authors' binary |
| Bundle | `$BBI_ARTIFACTS/v1.0.0/bundle/bbi-evidence-v1.0.0.tar.gz`, 19,733,616 bytes, SHA-256 `547db91e7051c0f61b0caadd6e2c9cb361b0ca395160568c67e29e8590076228`, copied and unpacked into a new directory |
| Platform | macOS 26.7.5, arm64, Apple M4 Pro. **Same host as the matrix run** |
| Tools | uv 0.12.21, CPython 3.13.7 (`uv venv --python 3.13`), Git 2.54.0 |
| Locked packages | `uv.lock` SHA-256 `00317697…`, NumPy 2.2.5, Matplotlib 3.10.1, pytest 9.2.0, Ruff 0.11.7, pre-commit 4.2.0 |

## Checks

Each command ran from the root of the new clone unless the row says otherwise.

| # | Check | Command | Result |
|---|---|---|---|
| 1 | Install | `uv venv --python 3.13` then `uv sync --locked` | Pass, 9 s |
| 2 | Short example | `uv run --no-sync python src/reproduce.py example` | Pass, status 0. The five closing lines of the README, with the batch ID. 31 s on the first run, 4 s on the second |
| 3 | Fixed-seed repeat | Example run twice. Comparison of the episode rows of `records.jsonl` without IDs and times | Pass. 10 of 10 episodes equal in all 16 fields, including every return, TD error and action count |
| 4 | Dry run of the protocol | `src/reproduce.py full --discount all --variant all --dry-run` | Pass, status 0. 14 configurations, 700 distinct trials, 420,000 episodes, 210,000,000 training steps and 210,000,000 evaluation steps. Nothing trained, no `logs/0.9` or `logs/0.85` |
| 5 | Dry run of the reproduction guide | `src/reproduce.py full --discount 0.9 --variant bbi --seeds 11-13 --dry-run` | Pass. Output as documented, with `Workers: 12` |
| 6 | Tests | `uv run --no-sync pytest` | Pass: 342 passed, 1 warning (Pydantic deprecation, in a dependency), 3 min |
| 7 | Ruff | `uv sync --locked --extra dev`, then `ruff check src tests docs` and `ruff check src` | Pass. Ruff comes with the `dev` extra of CONTRIBUTING, not with the README install |
| 8 | Contribution flow | `uv run --no-sync pytest "tests/test_training.py::test_configuration_trains[goright_bbi]"`, `pre-commit install`, `pre-commit run --all-files` | **Failed, then passed.** `detect-private-key` flagged a test string in `tests/test_bundle.py`. After the fix, all hooks pass |
| 9 | Committed outputs | `shasum -a 256 -c --ignore-missing analysis-outputs.sha256` in `docs/results/v1.0.0/` | Pass, 6 files |
| 10 | Bundle checksums | `shasum -a 256 -c` on the archive, then `shasum -a 256 -c --quiet SHA256SUMS` in the unpacked directory | Pass. 75 listed files, 76 files with `SHA256SUMS`, 233,701,877 bytes. SHA-256 of `SHA256SUMS`: `75559c89…`, as in the bundle record |
| 11 | Bundle verify | `src/bundle.py verify "$WORK/bbi-evidence-v1.0.0"` | Pass: `Bundle: OK, 75 files` |
| 12 | Validation of the 700 trials, offline | `src/validate.py` for each discount, as [Regenerate offline](../reproduction.md#regenerate-offline) shows | Pass. VALID, 350 of 350 trials and 210,000 of 210,000 rows for each discount. Both reports equal the bundled ones byte for byte |
| 13 | Analysis, offline | `src/analyze.py` on the 14 bundled batches, then `diff -r` with `analysis/` | Pass. 14 outputs equal byte for byte, and each matches `analysis-outputs.sha256`. Validation and analysis took 18 s |
| 14 | Same at the analysis revision | Checks 12 and 13 in a worktree at `797ef2e`, the `analysis.revision` of `identity.json` | Pass, identical outputs. `src/bbi/analysis.py`, `src/bbi/validation.py`, the commands, `configs/` and `uv.lock` are the same at both revisions |
| 15 | Independent recompute | A script that uses only the standard library and none of the project code. It recomputes F, A and L of each named attempt from `records.jsonl`, then the intervals and the curves | Pass. `trials.csv` (700 rows), `metrics.csv` (28 rows) and `curves.csv` (14 × 501 points) agree to 10⁻⁹ |
| 16 | Report against data | 108 values of [the report](../results.md) and the README, at their printed precision: tables, claim contrasts, first episode at 0.775, left shares, the γ = 0.85 counts and the three first-episode trials | Pass. All agree within half a unit of the last printed digit. The README alt text says "levels near" 1.78 and 1.55. These are levels of the plateau: Perfect ranges from 1.71 to 1.82 after step 110,000 and BBI levels near 1.55 |
| 17 | Figures | Look at the four PNG figures in `docs/results/v1.0.0/` | Pass, with a correction. Titles, axes, legends, `n = 50` and captions agree with the report. The γ = 0.85 curves dip below 0 at step 50,000, and the report said "flat at 0" |
| 18 | Links | Every relative link and anchor in the tracked Markdown files, and every external URL with its HTTP status | Pass. No broken relative link. 17 external URLs return 200, including the paper, the authors' code at `6cdce26`, `goright` at `808e769`, the issue template and the DOI |
| 19 | Badges | CI, Python and license badges against `ci.yml`, `pyproject.toml` and `LICENSE` | Pass. CI shows passing, and the CI run at `0b928a4` succeeded. CI tests Python 3.10 and 3.13. 3.11 and 3.12 were not run here |
| 20 | Citation | `cffconvert --validate`, and the README BibTeX against `CITATION.cff` | Pass. Valid for CFF 1.2.0. Same authors, journal, volume and pages. The bundled `CITATION.cff` equals the candidate's |
| 21 | Findings and limitations | README summary against the report | Pass. The same four verdicts, numbers, deviation (F19) and limitations |

"Offline": `UV_OFFLINE=1`, and the macOS sandbox denied the process all network access.

## Corrections

| File | Deviation | Correction | Rechecked |
|---|---|---|---|
| `tests/test_bundle.py` | `pre-commit run --all-files` fails on `main`: the fixture string of the private-content scan looks like a private key | The string is now built from two parts, with the same value | Hooks, `tests/test_bundle.py` (21 passed) and Ruff all pass |
| `docs/results.md` | "The γ = 0.85 curves are flat at 0". At step 50,000 the curves of Perfect, Sample (h = 5) and BBI are −0.0003, −0.0004 and −0.0002, from the first-episode right actions | The sentence now gives the dip. The finding does not change | Values from `curves.csv`. Links |
| `docs/results.md` | The limitation "One run, one host" calls this verification a later step | It links this record and says it used the same host | Links |
| `README.md`, `docs/reproduction.md` | "A few seconds" for the short example. The first run after an install took 31 s | Both now say that the first run takes about half a minute | Links |

## Deviations

None of these blocks a supported workflow.

- **Same host.** The clone, the caches and the environment were new, but the host was the one that ran the trials. A check on another machine or OS was not done.
- **The staged bundle predates the candidate.** Its `analysis.dirty` is `true`, and its `REPRODUCTION.md` is the guide before the README revision. As planned, the release rebuilds the bundle from a clean checkout of the release commit ([release verification](../reproduction.md#release-verification)).
- **Ruff is not in the README install.** `uv sync --locked` installs pytest, through the default `dev` dependency group, but not Ruff, which is in the `dev` extra. The README gives no command for either. Its Contributing section points to CONTRIBUTING for the tests and lint checks. The release could point from the README install to the [CONTRIBUTING install](../../CONTRIBUTING.md#set-up) and its checks.
- **Release metadata.** `pyproject.toml` has version `0.1.0`, and `CITATION.cff` has no `version` or `date-released`. The release should set them.
- **`LICENSE` copyright.** The MIT license names "Preferred Networks, Inc." as the 2020 copyright holder, and the bundle carries it as `LICENSE-CODE`. The owner should confirm the holder before release.
