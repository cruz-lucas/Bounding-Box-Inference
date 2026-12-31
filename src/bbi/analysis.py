"""Learning curves and comparison tables of a validated matrix run. See docs/analysis.md.

The analysis trains nothing. It validates the batches first and reads only the attempts that a
valid full report names. Every rule and boundary comes from docs/experiments.md, version 1.0.0.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from bbi.protocol import load_trials
from bbi.validation import REPORT_VERSION, summarize, validate

SUMMARY_VERSION = 1
PROTOCOL_VERSION = "1.0.0"
_PARAMETERS = load_trials()[0].parameters
N_EPISODES = _PARAMETERS["n_episodes"]  # 600
N_STEPS = _PARAMETERS["n_steps"]  # 500
WINDOW = 100  # trailing mean
FINAL = 100  # final-100 mean and left count

LABELS = {
    "q_learning": "Q-learning",
    "perfect": "Perfect",
    "expectation_h2": "Expect (h = 2)",
    "expectation_h5": "Expect (h = 5)",
    "sampling_h2": "Sample (h = 2)",
    "sampling_h5": "Sample (h = 5)",
    "bbi": "BBI",
}
VARIANTS = tuple(LABELS)
BASELINES = VARIANTS[:6]  # Figure 1 right
SELECTED = ("q_learning", "perfect", "bbi")  # Figure 2 left, partial
MAIN, CONTROL = 0.9, 0.85

# Decision rules of docs/experiments.md.
MIN_SEEDS = 45
BASELINE_FINAL = (1.40, 1.70)
BASELINE_AREA = (0.51, 0.63)
NO_WORSE = -0.15
FASTER = 0.35
CONTROL_PASS = 45
CONTROL_RIGHT = 6
REACH = 0.775
# Comparison harness, gamma = 0.9: final-100 mean and area.
HARNESS = {
    "perfect": (1.75, 1.63),
    "bbi": (1.56, 1.30),
    "q_learning": (1.55, 0.57),
    "sampling_h2": (0.10, 0.09),
    "sampling_h5": (0.00, 0.00),
    "expectation_h2": (0.00, 0.00),
    "expectation_h5": (0.00, 0.00),
}
HARNESS_MARK = (0.15, 0.06)

REPRODUCED = "reproduced"
PARTIAL = "partially reproduced"
NOT_REPRODUCED = "not reproduced"
NO_VERDICT = "no verdict, insufficient data"

# Fixed colour and line of each variant in every figure.
STYLES = {
    "q_learning": ("#257de0", "-"),
    "perfect": ("#f47230", "-"),
    "expectation_h2": ("#00b894", "--"),
    "expectation_h5": ("#f2a600", "-"),
    "sampling_h2": ("#ee7fac", "--"),
    "sampling_h5": ("#008a17", "-"),
    "bbi": ("#6a4ce2", "-"),
}


class AnalysisError(Exception):
    """The evidence is incomplete or corrupt. Nothing is written."""


@dataclass(frozen=True)
class TrialData:
    """Greedy evaluations of one complete trial, by episode 1 to N."""

    trial_id: str
    returns: np.ndarray  # eval/discounted_return
    left: np.ndarray  # eval/left_actions
    steps: np.ndarray  # env_step


Key = Tuple[float, str]
Data = Dict[Key, Dict[int, TrialData]]


# Statistics


def t_quantile(df: int, p: float = 0.975) -> float:
    """Quantile of Student's t with integer degrees of freedom, from its exact distribution."""
    if df < 1 or not 0.5 < p < 1:
        raise ValueError("needs df >= 1 and 0.5 < p < 1")

    def central(t: float) -> float:  # P(|T| < t), Abramowitz and Stegun 26.7.3 and 26.7.4
        theta = math.atan(t / math.sqrt(df))
        c2 = math.cos(theta) ** 2
        if df % 2:
            term, total = 1.0, 0.0
            for k in range((df - 1) // 2):
                total += term
                term *= c2 * (2 * k + 2) / (2 * k + 3)
            return 2 / math.pi * (theta + math.sin(theta) * math.cos(theta) * total)
        term, total = 1.0, 0.0
        for k in range(df // 2):
            total += term
            term *= c2 * (2 * k + 1) / (2 * k + 2)
        return math.sin(theta) * total

    low, high = 0.0, 1e6
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if central(middle) < 2 * p - 1 else (low, middle)
    return (low + high) / 2


def interval(values) -> dict:
    """Mean over trials, standard error with n - 1, and the 95% interval with Student's t."""
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    out = {"n": n, "mean": None, "sd": None, "se": None, "t": None, "lower": None, "upper": None}
    if n == 0:
        return out
    if np.all(x == x[0]):
        mean, sd = float(x[0]), 0.0  # The interval is the single value, without rounding.
    else:
        mean, sd = float(x.mean()), float(x.std(ddof=1))
    out["mean"] = mean
    if n < 2:
        return out
    se, t = sd / math.sqrt(n), t_quantile(n - 1)
    out.update(sd=sd, se=se, t=t, lower=mean - t * se, upper=mean + t * se)
    return out


def trailing_mean(returns: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """T(e) for e = window to N: the mean of the episodes e - window + 1 to e."""
    total = np.concatenate(([0.0], np.cumsum(returns, dtype=float)))
    return (total[window:] - total[:-window]) / window


def final_mean(returns: np.ndarray, final: int = FINAL) -> float:
    return float(np.mean(returns[-final:]))


def area(returns: np.ndarray) -> float:
    """Area under the unsmoothed curve divided by its length: the mean of all episodes."""
    return float(np.mean(returns))


def curve(trials: List[TrialData], window: int = WINDOW) -> dict:
    """Mean and standard error across trials of the trailing mean of each trial."""
    steps = {tuple(trial.steps) for trial in trials}
    if len(steps) != 1:
        raise AnalysisError("the trials of a configuration have different training steps")
    smoothed = np.array([trailing_mean(trial.returns, window) for trial in trials])
    n = len(trials)
    se = smoothed.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full(smoothed.shape[1], 0.0)
    step = np.array(steps.pop())[window - 1 :]
    return {
        "episode": np.arange(window, window + len(step)),
        "step": step,
        "n": n,
        "mean": smoothed.mean(axis=0),
        "se": se,
    }


def check_alignment(step: np.ndarray) -> dict:
    """The curves start at step 50,000 (e = 100) and end at 300,000 (e = 600): 501 windows."""
    expected = (WINDOW * N_STEPS, N_EPISODES * N_STEPS, N_EPISODES - WINDOW + 1)
    found = (int(step[0]), int(step[-1]), len(step))
    if found != expected or np.any(np.diff(step) != N_STEPS):
        raise AnalysisError(f"curve windows {found} do not align with {expected}")
    return dict(zip(("first_step", "last_step", "windows"), found, strict=True))


def paired(terms, seeds) -> dict:
    """Interval of sum(coefficient * value) in each seed. terms: (coefficient, {seed: value})."""
    return interval(sum(c * values[s] for c, values in terms) for s in seeds)


# Loading


def load(report: dict, batch_dirs) -> Tuple[Data, Dict[Key, List[int]]]:
    """Episodes of the attempts that a valid full report names, and the expected seeds."""
    if report.get("report_version") != REPORT_VERSION:
        raise AnalysisError(f"the analysis needs report_version {REPORT_VERSION}")
    if report.get("mode") != "full":
        raise AnalysisError("example data are not a reproduction")
    if report.get("valid") is not True:
        raise AnalysisError("the validation report is not valid")
    if set(report["selection"]["variants"]) != set(VARIANTS):
        raise AnalysisError("the selection needs all seven variants")
    if (report["expected"]["episodes"], report["expected"]["steps"]) != (N_EPISODES, N_STEPS):
        raise AnalysisError("the report does not have the lengths of the protocol")

    paths = {Path(path).name: Path(path) for path in batch_dirs}
    wanted, expected = {}, defaultdict(list)
    for trial in report["trials"]:
        key = (trial["discount"], trial["variant"])
        expected[key].append(trial["seed"])
        if trial["status"] == "valid":
            wanted[trial["attempt"]["attempt_id"]] = trial
        elif trial["status"] != "declared_missing":
            raise AnalysisError(f"trial {trial['trial_id']} is {trial['status']}")

    rows = defaultdict(list)
    for batch_id in sorted({trial["attempt"]["batch_id"] for trial in wanted.values()}):
        if batch_id not in paths:
            raise AnalysisError(f"batch {batch_id} of the report was not given")
        for row in read_rows(paths[batch_id] / "records.jsonl"):
            if row.get("record") == "episode" and row.get("attempt_id") in wanted:
                rows[row["attempt_id"]].append(row)

    data: Data = defaultdict(dict)
    for attempt_id, trial in wanted.items():
        key = (trial["discount"], trial["variant"])
        data[key][trial["seed"]] = trial_data(trial["trial_id"], rows[attempt_id])
    return dict(data), {key: sorted(seeds) for key, seeds in expected.items()}


def read_rows(path: Path):
    lines = path.read_bytes().split(b"\n")
    lines.pop()  # Empty, or the partial line of a killed process, which the validator allows.
    for number, line in enumerate(lines, 1):
        try:
            yield json.loads(line)
        except ValueError as e:
            raise AnalysisError(f"{path}, line {number}: not JSON") from e


def trial_data(trial_id: str, rows: list) -> TrialData:
    """Check the episodes of one attempt again and order them. The order of lines is free."""
    rows = sorted(rows, key=lambda row: row["episode"])
    if [row["episode"] for row in rows] != list(range(1, N_EPISODES + 1)):
        raise AnalysisError(f"{trial_id}: episodes are not 1 to {N_EPISODES} once each")
    returns = np.array([row["eval/discounted_return"] for row in rows], dtype=float)
    if not np.all(np.isfinite(returns)):
        raise AnalysisError(f"{trial_id}: a return is not finite")
    for row in rows:
        left, steps = row["eval/left_actions"], row["eval/steps"]
        if type(left) is not int or not 0 <= left <= steps:
            raise AnalysisError(f"{trial_id}, episode {row['episode']}: eval/left_actions {left}")
    left = np.array([row["eval/left_actions"] for row in rows], dtype=int)
    steps = np.array([row["env_step"] for row in rows], dtype=int)
    if np.any(steps != N_STEPS * np.arange(1, N_EPISODES + 1)):
        raise AnalysisError(f"{trial_id}: env_step is not {N_STEPS} x episode")
    return TrialData(trial_id, returns, left, steps)


# Analysis


def analyse(data: Data, expected: Dict[Key, List[int]]) -> Tuple[dict, Dict[Key, dict]]:
    """Summary of docs/analysis.md and the curve of each configuration."""
    discounts = sorted({discount for discount, _ in expected}, reverse=True)
    for discount in discounts:
        absent = [v for v in VARIANTS if (discount, v) not in expected]
        if absent:
            raise AnalysisError(f"discount {discount} has no trials of {', '.join(absent)}")

    curves, alignment, configurations = {}, None, []
    for discount in discounts:
        for variant in VARIANTS:
            key = (discount, variant)
            trials = data.get(key, {})
            if trials:
                curves[key] = curve([trials[s] for s in sorted(trials)])
                alignment = check_alignment(curves[key]["step"])
            configurations.append(
                {
                    "discount": discount,
                    "variant": variant,
                    "label": LABELS[variant],
                    "expected": len(expected[key]),
                    "complete": len(trials),
                    "missing_seeds": sorted(set(expected[key]) - set(trials)),
                    "final_mean": interval(final_mean(t.returns) for t in trials.values()),
                    "area": interval(area(t.returns) for t in trials.values()),
                }
            )
    if alignment is None:
        raise AnalysisError("no complete trial")

    summary = {
        "summary_version": SUMMARY_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "measure": "eval/discounted_return of the greedy policy",
        "measurements": {
            "episodes": N_EPISODES,
            "steps": N_STEPS,
            "window": WINDOW,
            "final": FINAL,
            "uncertainty": "mean over trials, SE with n - 1, 95% interval with Student's t",
        },
        "alignment": alignment,
        "discounts": discounts,
        "configurations": configurations,
        "claims": {},
        "reported": {},
    }
    if MAIN in discounts:
        summary["claims"].update(main_claims(data, expected))
        summary["reported"].update(main_reported(data, curves))
    if CONTROL in discounts:
        summary["claims"]["claim_4"] = claim_4(data, expected)
    return summary, curves


def measures(data: Data, discount: float):
    final = {
        v: {s: final_mean(t.returns) for s, t in data.get((discount, v), {}).items()}
        for v in VARIANTS
    }
    areas = {
        v: {s: area(t.returns) for s, t in data.get((discount, v), {}).items()} for v in VARIANTS
    }
    return final, areas


def shared_seeds(values: dict, variants) -> list:
    return sorted(set.intersection(*(set(values[v]) for v in variants)))


def main_claims(data: Data, expected) -> dict:
    """Baseline check and claims 1 to 3, gamma = 0.9."""
    F, A = measures(data, MAIN)
    q = "q_learning"
    f_q, a_q = interval(F[q].values()), interval(A[q].values())
    baseline = {
        "final_mean": f_q["mean"],
        "area": a_q["mean"],
        "final_range": list(BASELINE_FINAL),
        "area_range": list(BASELINE_AREA),
        "passes": f_q["mean"] is not None
        and BASELINE_FINAL[0] <= f_q["mean"] <= BASELINE_FINAL[1]
        and BASELINE_AREA[0] <= a_q["mean"] <= BASELINE_AREA[1],
    }
    complete = {v: len(F[v]) == len(expected[(MAIN, v)]) for v in VARIANTS}

    def unselective_fails(v, seeds):
        f = paired([(1, F[v]), (-0.5, F[q])], seeds)
        a = paired([(1, A[v]), (-0.5, A[q])], seeds)
        return {
            "final_minus_half_q": f,
            "area_minus_half_q": a,
            "fails": f["upper"] < 0 and a["upper"] < 0,
        }

    def claim(variants, rule):
        seeds = shared_seeds(F, variants)
        result = {"variants": list(variants), "seeds": len(seeds), "limited_by": []}
        if len(seeds) < MIN_SEEDS:
            return {**result, "outcome": NO_VERDICT}
        outcome, details = rule(seeds)
        if outcome == REPRODUCED:
            if not baseline["passes"]:
                result["limited_by"].append("the baseline check fails")
            result["limited_by"] += [
                f"trials of {v} are missing" for v in variants if not complete[v]
            ]
            if result["limited_by"]:
                outcome = PARTIAL
        return {**result, "outcome": outcome, **details}

    unselective = ("expectation_h2", "expectation_h5", "sampling_h2", "sampling_h5")

    def rule_1(seeds):
        tests = {v: unselective_fails(v, seeds) for v in unselective}
        failing = sum(test["fails"] for test in tests.values())
        outcome = REPRODUCED if failing == 4 else PARTIAL if failing >= 2 else NOT_REPRODUCED
        return outcome, {"failing": failing, "tests": tests}

    def rule_2(seeds):
        failure = unselective_fails("expectation_h5", seeds)
        better = paired([(1, F["bbi"]), (-1, F["expectation_h5"]), (-0.5, F[q])], seeds)
        no_worse = paired([(1, F["bbi"]), (-1, F[q])], seeds)
        conditions = {
            "failure": failure["fails"],
            "better_than_unselective": better["lower"] > 0,
            "no_worse_than_q_learning": no_worse["lower"] > NO_WORSE,
        }
        if all(conditions.values()):
            outcome = REPRODUCED
        elif conditions["failure"] and conditions["better_than_unselective"]:
            outcome = PARTIAL
        else:
            outcome = NOT_REPRODUCED
        details = {
            "conditions": conditions,
            "expectation_h5_failure": failure,
            "bbi_minus_expectation_h5_minus_half_q": better,
            "bbi_minus_q_learning": no_worse,
            "no_worse_boundary": NO_WORSE,
        }
        return outcome, details

    def rule_3(seeds):
        difference = paired([(1, A["bbi"]), (-1, A[q])], seeds)
        lower = difference["lower"]
        outcome = REPRODUCED if lower > FASTER else PARTIAL if lower > 0 else NOT_REPRODUCED
        return outcome, {"area_bbi_minus_q_learning": difference, "boundary": FASTER}

    return {
        "baseline_check": baseline,
        "claim_1": claim((q, *unselective), rule_1),
        "claim_2": claim((q, "expectation_h5", "bbi"), rule_2),
        "claim_3": claim((q, "bbi"), rule_3),
    }


def main_reported(data: Data, curves) -> dict:
    """Comparisons without a verdict, gamma = 0.9."""
    F, A = measures(data, MAIN)

    def contrast(a, b):
        seeds = shared_seeds(F, (a, b))
        return {
            "seeds": len(seeds),
            "final_mean": paired([(1, F[a]), (-1, F[b])], seeds),
            "area": paired([(1, A[a]), (-1, A[b])], seeds),
        }

    harness = []
    for v in VARIANTS:
        f, a = interval(F[v].values())["mean"], interval(A[v].values())["mean"]
        f_diff = None if f is None else f - HARNESS[v][0]
        a_diff = None if a is None else a - HARNESS[v][1]
        harness.append(
            {
                "variant": v,
                "harness_final_mean": HARNESS[v][0],
                "harness_area": HARNESS[v][1],
                "final_mean_difference": f_diff,
                "area_difference": a_diff,
                "marked": (f_diff is not None and abs(f_diff) > HARNESS_MARK[0])
                or (a_diff is not None and abs(a_diff) > HARNESS_MARK[1]),
            }
        )

    reach = {}
    for v in SELECTED:
        c = curves.get((MAIN, v))
        hits = [] if c is None else np.flatnonzero(c["mean"] >= REACH)
        reach[v] = {
            "episode": int(c["episode"][hits[0]]) if len(hits) else None,
            "step": int(c["step"][hits[0]]) if len(hits) else None,
        }

    return {
        "harness": harness,
        "harness_marks": {"final_mean": HARNESS_MARK[0], "area": HARNESS_MARK[1]},
        "perfect_minus_q_learning": contrast("perfect", "q_learning"),
        "expectation_h2_minus_h5": contrast("expectation_h2", "expectation_h5"),
        "sampling_h2_minus_h5": contrast("sampling_h2", "sampling_h5"),
        "first_reach": {"threshold": REACH, "variants": reach},
    }


def claim_4(data: Data, expected) -> dict:
    """Low-discount control: a complete trial passes when every final action is left."""
    full = FINAL * N_STEPS
    variants = {}
    for v in VARIANTS:
        trials = data.get((CONTROL, v), {})
        counts = {s: int(t.left[-FINAL:].sum()) for s, t in trials.items()}
        right = [t for t in trials.values() if np.any(t.left < N_STEPS)]
        variants[v] = {
            "expected": len(expected[(CONTROL, v)]),
            "complete": len(trials),
            "passing": sum(count == full for count in counts.values()),
            "right_action": sum(count != full for count in counts.values()),
            "missing": len(expected[(CONTROL, v)]) - len(trials),
            "left_share": sum(counts.values()) / (full * len(trials)) if trials else None,
            "trials_with_right_action_in_any_episode": len(right),
            "episodes_with_right_action": int(sum(np.sum(t.left < N_STEPS) for t in right)),
        }
    total = sum(entry["expected"] for entry in variants.values())
    bbi = variants["bbi"]
    if sum(entry["passing"] for entry in variants.values()) == total:
        outcome = REPRODUCED
    elif bbi["passing"] >= CONTROL_PASS:
        outcome = PARTIAL
    elif bbi["right_action"] >= CONTROL_RIGHT:
        outcome = NOT_REPRODUCED
    else:
        outcome = NO_VERDICT
    return {
        "discount": CONTROL,
        "outcome": outcome,
        "trials": total,
        "full_left_count": full,
        "evidence": "eval/left_actions in evaluation episodes 501 to 600",
        "variants": variants,
    }


# Outputs


FIGURES = {
    "figure1_right": (BASELINES, "Figure 1 right: the six baselines"),
    "figure2_left": (SELECTED, "Figure 2 left, partial: Q-learning, Perfect and BBI only"),
}


def write_outputs(out: Path, summary, curves, data: Data, report: dict) -> List[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def table(name, header, rows):
        path = out / name
        with path.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        written.append(path)

    fields = ("n", "mean", "sd", "se", "t", "lower", "upper")
    table(
        "metrics.csv",
        ("discount", "variant", "measure", "expected", *fields),
        [
            (c["discount"], c["variant"], measure, c["expected"], *(c[measure][k] for k in fields))
            for c in summary["configurations"]
            for measure in ("final_mean", "area")
        ],
    )
    table(
        "curves.csv",
        ("discount", "variant", "episode", "step", "n", "mean", "se"),
        [
            (d, v, int(e), int(s), c["n"], float(m), float(se))
            for (d, v), c in curves.items()
            for e, s, m, se in zip(c["episode"], c["step"], c["mean"], c["se"], strict=True)
        ],
    )
    keys = sorted(data, key=lambda k: (-k[0], VARIANTS.index(k[1])))
    table(
        "trials.csv",
        ("trial_id", "discount", "variant", "seed", "final_mean", "area", "final_left_actions"),
        [
            (
                t.trial_id,
                d,
                v,
                s,
                final_mean(t.returns),
                area(t.returns),
                int(t.left[-FINAL:].sum()),
            )
            for d, v in keys
            for s, t in sorted(data[(d, v)].items())
        ],
    )
    table(
        "right_actions.csv",
        ("trial_id", "discount", "variant", "seed", "episode", "left_actions", "final_100"),
        [
            (t.trial_id, d, v, s, e, int(t.left[e - 1]), e > N_EPISODES - FINAL)
            for d, v in keys
            if d == CONTROL
            for s, t in sorted(data[(d, v)].items())
            for e in map(int, np.flatnonzero(t.left < N_STEPS) + 1)
        ],
    )
    for name, value in (("summary.json", summary), ("validation.json", report)):
        path = out / name
        path.write_text(json.dumps(value, indent=1) + "\n")
        written.append(path)
    written += plot(out, summary, curves)
    return written


def plot(out: Path, summary, curves) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    counts = {(c["discount"], c["variant"]): c for c in summary["configurations"]}
    written = []
    for discount in summary["discounts"]:
        for name, (variants, title) in FIGURES.items():
            fig, ax = plt.subplots(figsize=(8, 5))
            for v in variants:
                entry, c = counts[(discount, v)], curves.get((discount, v))
                n, total = entry["complete"], entry["expected"]
                coverage = f"n = {n}" if n == total else f"n = {n} of {total}, partial"
                label = f"{LABELS[v]}, {coverage}"
                color, line = STYLES[v]
                if c is None:
                    ax.plot([], [], color=color, linestyle=line, label=f"{LABELS[v]}, no trials")
                    continue
                ax.fill_between(
                    c["step"], c["mean"] - c["se"], c["mean"] + c["se"],
                    color=color, alpha=0.2, linewidth=0,
                )  # fmt: skip
                ax.plot(c["step"], c["mean"], color=color, linestyle=line, linewidth=2, label=label)
            ax.set_xlim(0, N_EPISODES * N_STEPS)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.set_xlabel("Training steps (one greedy evaluation after each 500 steps)")
            ax.set_ylabel(
                f"Discounted return, γ = {discount}\n(trailing mean of {WINDOW} evaluations)"
            )
            context = "" if discount == MAIN else ", control of Appendix C"
            ax.set_title(f"{title}\nγ = {discount}{context}", loc="left", fontsize=11)
            ax.grid(color="#dddddd", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=9, loc="best")
            note = (
                f"Our trials, protocol {PROTOCOL_VERSION}. Line: mean across trials of the trailing "
                f"mean of each trial, from episode {WINDOW} (step {WINDOW * N_STEPS:,}).\n"
                "Band: ±1 standard error across trials, for display only. n: complete trials."
            )
            if name == "figure2_left":
                note += " The other curves of Figure 2 left are out of scope."
            ax.annotate(
                note, xy=(0, -0.2), xycoords="axes fraction", va="top", fontsize=8, color="#666666"
            )
            stem = out / f"{name}_gamma{discount}"
            fig.savefig(f"{stem}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
            fig.savefig(
                f"{stem}.pdf",
                bbox_inches="tight",
                metadata={"CreationDate": None, "Producer": None},
            )
            plt.close(fig)
            written += [Path(f"{stem}.png"), Path(f"{stem}.pdf")]
    return written


def describe(summary: dict) -> str:
    lines = [f"Analysis of discounts {', '.join(map(str, summary['discounts']))}"]
    a = summary["alignment"]
    lines.append(f"Curves: {a['windows']} windows, steps {a['first_step']:,} to {a['last_step']:,}")
    for c in summary["configurations"]:
        f, ar = c["final_mean"], c["area"]

        def show(x):
            return "n/a" if x["mean"] is None else f"{x['mean']:.3f} ± {x['se'] or 0:.3f}"

        lines.append(
            f"  {c['discount']} {c['variant']:<15} n = {c['complete']}/{c['expected']}  "
            f"final-100 {show(f)}  area {show(ar)}"
        )
    for name, claim in summary["claims"].items():
        if "outcome" in claim:
            lines.append(f"{name}: {claim['outcome']}")
    return "\n".join(lines)


def run(batch_dirs, out: Path, **options) -> dict:
    """Validate, analyse and write. Raises AnalysisError before it writes anything."""
    report = validate(batch_dirs, **options)
    if not report["valid"]:
        raise AnalysisError("validation failed:\n" + summarize(report))
    data, expected = load(report, batch_dirs)
    summary, curves = analyse(data, expected)
    write_outputs(out, summary, curves, data, report)
    return summary


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Figures and tables of a validated matrix run.")
    parser.add_argument("batches", nargs="+", type=Path, help="Batch directories")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the outputs")
    parser.add_argument("--discount", type=float, action="append", help="Select a discount")
    parser.add_argument("--revision", help="Git revision that every batch must have")
    parser.add_argument("--missing", type=Path, help="Declaration of missing trials")
    args = parser.parse_args(argv)
    try:
        summary = run(
            args.batches,
            args.out,
            discounts=args.discount,
            revision=args.revision,
            declaration=args.missing,
        )
    except AnalysisError as e:
        print(f"Analysis refused, nothing written: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        parser.error(str(e))
    print(describe(summary))
    print(f"Outputs in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
