#!/usr/bin/env python3
"""Plot fitted FAST spatial scale lambda against square root of time.

The input table is produced by analyze_fast.py, which fits each real-event time
window to p = p0 + (1-p0) A exp(-(r/lambda)^beta) at the published qubit
coordinates.  This script changes only the visualization/diagnostic axis; it
does not refit or tune the simulator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress


REQUIRED_COLUMNS = {
    "event",
    "start_ms",
    "end_ms",
    "midpoint_ms",
    "lambda_mm",
    "lambda_ci_low",
    "lambda_ci_high",
    "converged",
}


def load_estimates(path: Path) -> pd.DataFrame:
    estimates = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(estimates.columns)
    if missing:
        raise ValueError(f"lambda estimate table is missing columns: {sorted(missing)}")
    numeric = [
        "start_ms",
        "end_ms",
        "midpoint_ms",
        "lambda_mm",
        "lambda_ci_low",
        "lambda_ci_high",
    ]
    if not np.isfinite(estimates[numeric].to_numpy(dtype=float)).all():
        raise ValueError("lambda estimate table contains non-finite values")
    if (estimates["midpoint_ms"] < 0).any():
        raise ValueError("sqrt-time plot requires non-negative event-relative times")
    if (estimates["lambda_mm"] <= 0).any():
        raise ValueError("lambda estimates must be strictly positive")
    converged = estimates["converged"]
    if converged.dtype != bool:
        converged = converged.astype(str).str.lower().map({"true": True, "false": False})
    estimates = estimates.loc[converged.fillna(False)].copy()
    if estimates.empty:
        raise ValueError("no converged lambda estimates are available")
    estimates["sqrt_time_ms"] = np.sqrt(estimates["midpoint_ms"])
    return estimates.sort_values(["event", "midpoint_ms"])


def regression_summary(estimates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event, group in estimates.groupby("event", sort=True):
        if len(group) < 3 or group["sqrt_time_ms"].nunique() < 2:
            continue
        fit = linregress(group["sqrt_time_ms"], group["lambda_mm"])
        rows.append(
            {
                "event": int(event),
                "n_windows": int(len(group)),
                "intercept_mm": float(fit.intercept),
                "slope_mm_per_sqrt_ms": float(fit.slope),
                "slope_standard_error": float(fit.stderr),
                "r_squared": float(fit.rvalue**2),
                "p_value_slope": float(fit.pvalue),
            }
        )
    if not rows:
        raise ValueError("at least three time windows are required for a regression")
    return pd.DataFrame(rows)


def make_plot(estimates: pd.DataFrame, regressions: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for color_index, (event, group) in enumerate(estimates.groupby("event", sort=True)):
        color = colors(color_index % 10)
        x = group["sqrt_time_ms"].to_numpy(dtype=float)
        y = group["lambda_mm"].to_numpy(dtype=float)
        lower = group["lambda_ci_low"].to_numpy(dtype=float)
        upper = group["lambda_ci_high"].to_numpy(dtype=float)
        yerr = np.vstack((np.maximum(y - lower, 0), np.maximum(upper - y, 0)))
        axis.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o",
            ms=5,
            capsize=2.5,
            color=color,
            alpha=0.9,
            label=f"FAST event {int(event)} estimates",
        )

        row = regressions.loc[regressions["event"] == int(event)].iloc[0]
        fit_x = np.linspace(0, x.max(), 200)
        fit_y = row["intercept_mm"] + row["slope_mm_per_sqrt_ms"] * fit_x
        axis.plot(
            fit_x,
            fit_y,
            color=color,
            linestyle="--",
            linewidth=1.5,
            label=(
                f"event {int(event)} linear fit "
                f"($R^2$={row['r_squared']:.2f})"
            ),
        )

    axis.set(
        xlabel=r"Square root of time from onset, $\sqrt{t}$ ($\sqrt{\mathrm{ms}}$)",
        ylabel=r"Fitted spatial scale, $\lambda$ (mm)",
        title=r"Real FAST events: $\lambda$ versus $\sqrt{t}$",
    )
    axis.set_xlim(left=0)
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="analysis_results/stretched_parameters_over_time.csv",
        help="time-resolved lambda estimates produced by analyze_fast.py",
    )
    parser.add_argument(
        "--output",
        default="analysis_results/lambda_vs_sqrt_time.png",
    )
    parser.add_argument(
        "--summary",
        default="analysis_results/lambda_vs_sqrt_time_regression.csv",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    summary_path = Path(args.summary)
    estimates = load_estimates(input_path)
    regressions = regression_summary(estimates)
    make_plot(estimates, regressions, output_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    regressions.to_csv(summary_path, index=False)
    metadata = {
        "source": str(input_path),
        "events": int(estimates["event"].nunique()),
        "time_windows": int(len(estimates)),
        "x_axis": "sqrt(midpoint time from detected event onset), sqrt(ms)",
        "y_axis": "maximum-likelihood stretched-radial lambda, mm",
        "spatial_model": "p=p0+(1-p0)*A*exp(-(r/lambda)^beta)",
        "uncertainty": "95% parametric-bootstrap interval from analyze_fast.py",
        "regression": "separate unweighted OLS lambda=intercept+slope*sqrt(t) per event",
        "limitations": [
            "Only three high-resolution FAST events are available.",
            "Later estimates average over wider time windows, so midpoint time is an approximation.",
            "Linearity is a diffusion diagnostic, not by itself proof of microscopic diffusion.",
        ],
    }
    metadata_path = output_path.with_name(f"{output_path.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved {output_path} and {output_path.with_suffix('.svg')}")
    print(regressions.to_string(index=False))


if __name__ == "__main__":
    main()
