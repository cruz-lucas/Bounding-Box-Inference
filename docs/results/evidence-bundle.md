# Evidence bundle of protocol 1.0.0 (BBI-30)

Date: 2027-01-01. This records the staged [evidence bundle](../reproduction.md#evidence-bundle) of the matrix run of protocol 1.0.0, γ = 0.9 ([BBI-27](gamma-090.md)) and γ = 0.85 ([BBI-28](gamma-085.md)), and its checks. It is staged outside Git and not published: BBI-33 owns the release.

## Identity

| Item | Value |
|---|---|
| Location | `$BBI_ARTIFACTS/v1.0.0/bundle/`, on the run host |
| Archive | `bbi-evidence-v1.0.0.tar.gz`, 19,733,616 bytes (18.8 MiB) |
| Archive SHA-256 | `547db91e7051c0f61b0caadd6e2c9cb361b0ca395160568c67e29e8590076228`, also in `bbi-evidence-v1.0.0.tar.gz.sha256` |
| Unpacked | `bbi-evidence-v1.0.0/`, 76 files, 233,701,877 bytes (223 MiB) |
| `SHA256SUMS` | 75 files. Its SHA-256 is `75559c892dfe0004b854ccfbc4b801024759ddb9dd827cb5a228ae8978f6d6f4` |
| Bundle format | 1 ([ADR 6](../adr/0006-package-the-evidence-bundle.md)) |
| Trials | 700: 14 batches, the batch IDs of the run records, in `identity.json` under `batches` |
| Training | Revision `fbaf4cba71a1214037e4d63efb6bb2ed8076d8aa`, clean. Lockfile `00317697…`, Python 3.13.7, `goright` at `808e7699…` |
| Analysis | Revision `797ef2e72eb0021cc505be55bc67d0fef57d6602` with the uncommitted tooling of this change: `analysis.dirty` is `true`, and `analysis.changed` lists only the bundle tool, its test and documentation. `src/bbi/analysis.py`, `src/bbi/validation.py`, `configs/` and `uv.lock` are the same at both revisions. Lockfile `00317697…`, Python 3.13.7, NumPy 2.2.5, Matplotlib 3.10.1 |

The build copied only the portable files of both staging directories, after it checked each of them against the staged `SHA256SUMS`. It left out `mlruns/` and `console/`. Its scan found no credential, e-mail address, home path, user name or host name.

## Checks

| Check | Result |
|---|---|
| `shasum -a 256 -c bbi-evidence-v1.0.0.tar.gz.sha256` | OK |
| `shasum -a 256 -c --quiet SHA256SUMS` after unpacking into a new directory | OK, 75 files |
| `src/bundle.py verify` | `Bundle: OK, 75 files` |
| One byte added to a `records.jsonl` | `modified`, rejected, status 1. `shasum -c` also fails |
| A figure deleted | `missing`, rejected, status 1. `shasum -c` also fails |
| A file added | `unlisted`, rejected, status 1. `shasum -c` does not see it |
| `src/validate.py` on the unpacked batches, from a new clone at `797ef2e` with `uv sync --locked --offline` | VALID for each discount: 350 of 350 trials, 210,000 of 210,000 rows. Both reports equal the bundled ones byte for byte |
| `src/analyze.py` on the unpacked batches, same clone | 14 outputs, all equal byte for byte to `analysis/` of the bundle: the 8 figures (PNG and PDF), `summary.json`, the 4 CSV tables and `validation.json`. So the bundled figures come from the same numeric series as `curves.csv` and the tables |

No step trained an agent. The analysis took about 12 s, the whole build about a minute.

## Handoff to release verification

- **BBI-33** publishes the bundle. It rebuilds the bundle from a clean checkout of the release commit and runs the [release verification](../reproduction.md#release-verification). With the same staged data, the lines of `SHA256SUMS` for `data/`, `configs/`, `analysis/`, `environment/` and `protocol/` other than `analysis.md` must equal those of this bundle. `identity.json`, and so the archive digest, will differ by the analysis revision.
- **BBI-34** can link the [evidence bundle](../reproduction.md#evidence-bundle), [bundle layout](../reproduction.md#bundle-layout), [verify the bundle](../reproduction.md#verify-the-bundle) and [regenerate offline](../reproduction.md#regenerate-offline) sections, and this record for the staged bundle.
- **BBI-6** uses the same 14 batch IDs.
