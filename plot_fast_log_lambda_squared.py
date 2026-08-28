#!/usr/bin/env python3
"""Plot log(lambda^2) versus log(time) for the three real FAST events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, t as student_t


REQUIRED_COLUMNS = {
    "event",
    "midpoint_ms",
    "lambda_mm",
    "lambda_ci_low",
    "lambda_ci_high",
    "converged",
}


def prepare_estimates(path: Path) -> pd.DataFrame:
    estimates = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(estimates.columns)
    if missing:
        raise ValueError(f"FAST estimate table is missing {sorted(missing)}")
    valid = (
        estimates["converged"]
        & (estimates["midpoint_ms"] > 0)
        & (estimates["lambda_mm"] > 0)
        & (estimates["lambda_ci_low"] > 0)
        & (estimates["lambda_ci_high"] > 0)
    )
    estimates = estimates.loc[valid].copy()
    if estimates.empty:
        raise ValueError("no valid positive-time FAST lambda estimates")
    estimates["log_time"] = np.log(estimates["midpoint_ms"])
    estimates["log_lambda_squared"] = 2 * np.log(estimates["lambda_mm"])
    estimates["log_ci_low"] = 2 * np.log(estimates["lambda_ci_low"])
    estimates["log_ci_high"] = 2 * np.log(estimates["lambda_ci_high"])
    return estimates.sort_values(["event", "midpoint_ms"])


def event_regressions(estimates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event, group in estimates.groupby("event", sort=True):
        if len(group) < 3:
            continue
        fit = linregress(group["log_time"], group["log_lambda_squared"])
        critical = float(student_t.ppf(0.975, df=len(group) - 2))
        rows.append(
            {
                "event": int(event),
                "time_windows": int(len(group)),
                "intercept": float(fit.intercept),
                "power_exponent_alpha": float(fit.slope),
                "alpha_standard_error": float(fit.stderr),
                "alpha_ci_low": float(fit.slope - critical * fit.stderr),
                "alpha_ci_high": float(fit.slope + critical * fit.stderr),
                "r_squared": float(fit.rvalue**2),
                "p_value_alpha_zero": float(fit.pvalue),
                "ordinary_diffusion_reference_alpha": 1.0,
            }
        )
    if not rows:
        raise ValueError("at least three FAST time windows are required")
    return pd.DataFrame(rows)


def make_plot(estimates: pd.DataFrame, regressions: pd.DataFrame, output: Path) -> None:
    events = sorted(estimates["event"].unique())
    fig, axes = plt.subplots(1, len(events), figsize=(13.2, 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    colors = plt.get_cmap("tab10")
    for color_index, (axis, event) in enumerate(zip(axes, events)):
        color = colors(color_index)
        group = estimates[estimates["event"] == event]
        row = regressions[regressions["event"] == event].iloc[0]
        x = group["log_time"].to_numpy(dtype=float)
        y = group["log_lambda_squared"].to_numpy(dtype=float)
        yerr = np.vstack(
            (
                y - group["log_ci_low"].to_numpy(dtype=float),
                group["log_ci_high"].to_numpy(dtype=float) - y,
            )
        )
        axis.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o",
            color=color,
            markersize=5,
            capsize=2.5,
            label=r"fitted $\lambda^2$",
        )
        line_x = np.linspace(x.min(), x.max(), 200)
        fitted = row["intercept"] + row["power_exponent_alpha"] * line_x
        axis.plot(line_x, fitted, color=color, linewidth=2, label="power-law fit")
        diffusion_intercept = float(np.mean(y - x))
        axis.plot(
            line_x,
            diffusion_intercept + line_x,
            color="black",
            linestyle="--",
            linewidth=1.2,
            alpha=0.75,
            label=r"$\alpha=1$ diffusion reference",
        )
        axis.text(
            0.04,
            0.96,
            (
                f"$\\alpha$={row['power_exponent_alpha']:.3f}\n"
                f"95% CI [{row['alpha_ci_low']:.3f}, {row['alpha_ci_high']:.3f}]\n"
                f"$R^2$={row['r_squared']:.2f}"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "0.8"},
        )
        axis.set_title(f"FAST event {int(event)}")
        axis.set_xlabel(r"$\ln(t / \mathrm{ms})$")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\ln(\lambda^2 / \mathrm{mm}^2)$")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(r"FAST real events: $\ln(\lambda^2)$ versus $\ln(t)$", fontsize=15)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.82, wspace=0.08)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="analysis_results/stretched_parameters_over_time.csv",
    )
    parser.add_argument(
        "--output",
        default="analysis_results/fast_log_lambda_squared_vs_log_time.png",
    )
    args = parser.parse_args()
    estimates = prepare_estimates(Path(args.input))
    regressions = event_regressions(estimates)
    output = Path(args.output)
    make_plot(estimates, regressions, output)

    stem = output.with_suffix("")
    regression_path = stem.with_name(f"{stem.name}_regression.csv")
    metadata_path = stem.with_name(f"{stem.name}_metadata.json")
    regressions.to_csv(regression_path, index=False)
    metadata = {
        "source": args.input,
        "events": int(estimates["event"].nunique()),
        "spatial_model": "p=p0+(1-p0)*A*exp(-(r/lambda)^beta)",
        "regression": "separate OLS ln(lambda^2/mm^2)=intercept+alpha*ln(t/ms) per FAST event",
        "ordinary_diffusion_reference": "alpha=1",
        "uncertainty": {
            "points": "transformed 95% parametric-bootstrap lambda intervals",
            "alpha": "95% Student-t OLS interval across time windows",
        },
        "limitations": [
            "Only three FAST events are available.",
            "Time windows are not independent because they come from one event trajectory.",
            "A nonzero initial spatial scale can bend the early-time log-log relationship.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved {output} and {output.with_suffix('.svg')}")
    print(regressions.to_string(index=False))


if __name__ == "__main__":
    main()
