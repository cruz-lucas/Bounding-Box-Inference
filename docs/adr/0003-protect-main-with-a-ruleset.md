# 3. Protect main with a repository ruleset

Status: accepted

## Context

Parallel pull requests can each pass CI against a different snapshot of `main`, and their combination on `main` is never tested. CI results are advisory: nothing stops a merge with a failed or pending check, a direct push, a force push or the deletion of `main`. A single maintainer merges changes, and only one account has write access.

## Decision

- Protect `main` with one repository ruleset, `Protect main`, defined in [`.github/rulesets/protect-main.json`](../../.github/rulesets/protect-main.json).
- Require a pull request and resolved review conversations.
- Require the current GitHub Actions checks `lint`, `test (Python 3.10)` and `test (Python 3.13)` on a branch that is up to date with `main`.
- Block deletion and force pushes.
- Require zero approvals, so that the sole maintainer can merge a passing pull request. Allow no bypass actors.

[Branch protection](../branch_protection.md) has the procedure.

## Consequences

- Parallel development remains possible.
- After a merge, other open branches may need an update from `main` and another CI run.
- Renaming a required CI job needs a change to the ruleset at the same time.
- Revisit mandatory independent approval when a second reviewer with write access exists.
