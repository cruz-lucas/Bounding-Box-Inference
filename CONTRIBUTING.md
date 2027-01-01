# Contributing

You need a GitHub account, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). You do not need a full training run.

## Set up

Fork the repository, then clone your fork:

```bash
git clone https://github.com/<your-account>/Bounding-Box-Inference.git
cd Bounding-Box-Inference
```

Create the environment and install the locked packages:

```bash
uv venv --python 3.13
uv sync --locked --extra dev
```

Python 3.10 to 3.13 work. Without the first command, uv can choose Python 3.14, and the locked NumPy has no prebuilt package for it.

Install the Git hooks, so that they check the files in each commit:

```bash
uv run --no-sync pre-commit install
```

## Run the checks

Run every command from the repository root.

One configuration, trained for 2 episodes of 50 steps:

```bash
uv run --no-sync pytest "tests/test_training.py::test_configuration_trains[goright_bbi]"
```

Replace `goright_bbi` with the name of any file in [`configs/`](configs/), without `.gin`.

The full test suite and Ruff:

```bash
uv run --no-sync pytest
uv run --no-sync ruff check src tests docs
```

The first test run after an install can take more than a minute. The tests write their logs to temporary directories.

The hooks, on all tracked files:

```bash
uv run --no-sync pre-commit run --all-files
```

They run Ruff with the same version and rules as CI, and check spelling, file format and private keys. The first run downloads the hooks. Some hooks fix the file and then fail: stage the fix and run them again. CI runs only Ruff and the tests, so run the hooks before you open a pull request.

`src/main.py` runs the Gin files in `configs/`: quick experiments outside the protocol, with 100 seeds of 600 episodes on all CPU cores by default. A contribution does not need them. To check the whole pipeline in a few seconds, run `uv run --no-sync python src/reproduce.py example` on a clean checkout: see [Reproduction commands](docs/reproduction.md).

## Find your way

| Path | Content |
|---|---|
| [`configs/`](configs/) | One Gin file for each experiment |
| [`configs/experiment_matrix.json`](configs/experiment_matrix.json) | The 700 trials of the [reproduction protocol](docs/experiments.md) |
| [`src/main.py`](src/main.py) | Command line |
| [`src/train.py`](src/train.py) | Training loop, seeds and logs |
| [`src/reproduce.py`](src/reproduce.py) | Short example and trials of the matrix: [Reproduction commands](docs/reproduction.md) |
| [`src/resume.py`](src/resume.py) | Runs the incomplete trials of batches again: [Recovery](docs/recovery.md) |
| [`src/bbi/agents/agent.py`](src/bbi/agents/agent.py) | Agent: action choice, planning and Q-value update |
| [`src/bbi/models/`](src/bbi/models/) | Expectation, sampling and perfect models of the environment |
| [`src/bbi/utils/model_registry.py`](src/bbi/utils/model_registry.py) | Names of the models that a config can use |
| [`docs/experiment_records.md`](docs/experiment_records.md) | Files that a training run writes, and how to select results |
| [`src/bbi/analysis.py`](src/bbi/analysis.py) | Figures and tables of a validated matrix run: [Analysis](docs/analysis.md) |
| [`docs/adr/`](docs/adr/) | Decisions that are hard to reverse |
| [`tests/test_training.py`](tests/test_training.py) | Short training run of every file in `configs/`, including new ones |
| [`tests/test_planning.py`](tests/test_planning.py) | Models and agent updates |

The GoRight environment is in [its own repository](https://github.com/cruz-lucas/goright).

## Review findings and test results

[`docs/review.md`](docs/review.md) compares revision `a77f669` with the paper. It is a historical record, not the current status. Some findings are fixed: for example, the configurations that failed in F10 now train.

For the current status, run the tests on your checkout. Passing tests show that the code runs and that the tested rules hold. They do not show that the results of the paper are reproduced.

## Propose a change

1. For a bug, open a [bug report](https://github.com/cruz-lucas/Bounding-Box-Inference/issues/new?template=bug_report.md). For a change in experiment behavior, open an issue before you write the code.
2. Create a branch from `main`. Keep one purpose per pull request, without unrelated cleanup.
3. For a bug fix, add a test that fails without the fix.
4. Run the checks above. A documentation-only change does not need tests, but check its links.
5. Open a pull request against `main` and fill in the template. Say if a run with the same config and seed can now give a different result.

`main` accepts changes only through a pull request whose three CI checks pass on a branch that is up to date with `main`. If another pull request merges first, update your branch, as [Branch protection](docs/branch_protection.md) shows.

Remove private information, such as user names, file paths and tokens, from the logs you post.
