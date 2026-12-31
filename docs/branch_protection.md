# Branch protection

The repository ruleset [Protect main](https://github.com/cruz-lucas/Bounding-Box-Inference/rules/30977018) (ID `30977018`) protects `main`. [`.github/rulesets/protect-main.json`](../.github/rulesets/protect-main.json) is its reviewed definition. [ADR 3](adr/0003-protect-main-with-a-ruleset.md) gives the reasons.

The ruleset targets only `refs/heads/main`. It blocks deletion and force pushes. It requires a pull request with 0 approvals and resolved review conversations. It requires the `lint`, `test (Python 3.10)` and `test (Python 3.13)` checks from GitHub Actions (app ID `15368`) on a branch that is up to date with `main`. It has no bypass actors. Work branches have no rules.

The file sets `require_extra_approval_for_unattributed_changes` to `false`. GitHub sets it to `true` when it is left out. Then a pull request with a commit that GitHub cannot attribute to a user needs an approval, and no second account can give one.

The committed file does not protect the branch by itself. After a change to it, apply it again.

## Apply

Look for an existing ruleset first, so that you do not create a duplicate:

```bash
gh api "repos/cruz-lucas/Bounding-Box-Inference/rulesets?includes_parents=true"
```

If `Protect main` exists, update it:

```bash
gh api --method PUT repos/cruz-lucas/Bounding-Box-Inference/rulesets/30977018 \
  --input .github/rulesets/protect-main.json
```

If it does not exist, create it with `--method POST` on `.../rulesets` and record the new ID here. You can also import the file in **Settings > Rules > Rulesets > New ruleset > Import a ruleset**.

## Verify

```bash
gh api repos/cruz-lucas/Bounding-Box-Inference/rules/branches/main
gh api repos/cruz-lucas/Bounding-Box-Inference/rules/branches/<work-branch>
```

The first lists `deletion`, `non_fast_forward`, `pull_request` and `required_status_checks`. The second returns `[]`.

To check a pull request without merging it:

```bash
gh pr view <number> --json mergeStateStatus,mergeable
```

A pull request with all three checks passed and no commits missing from `main` is `CLEAN`. A pending or failed check gives `BLOCKED`. A branch behind `main` gives `BEHIND`.

## Update a branch after a parallel merge

When another pull request merges first, your branch is behind `main` and cannot merge. Bring in `main` and let CI run again:

```bash
git fetch origin
git merge origin/main
git push
```

The **Update branch** button on the pull request, or `gh pr update-branch <number>`, does the same on GitHub.

## Rename a required CI job

A required check that no job reports keeps every pull request blocked. In one pull request:

1. Rename the job in `.github/workflows/ci.yml` and the check in `.github/rulesets/protect-main.json`.
2. When its CI with the new name has passed, apply the ruleset with `PUT`, then merge the pull request.
3. Other open pull requests still report the old name. Update them from `main`, so that CI runs with the new name.

## Disable for recovery

Disable only this ruleset, and keep its definition:

```bash
gh api --method PUT repos/cruz-lucas/Bounding-Box-Inference/rulesets/30977018 \
  -f enforcement=disabled
```

This changes only the enforcement: the rules stay as they are. Do the recovery, then activate it again with `-f enforcement=active`, or apply the file again. Check the result as in [Verify](#verify).
