#!/usr/bin/env python3
"""Plot log(lambda^2) against log(time) for filtered MAIN real-event fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_ESTIMATE_COLUMNS = {
    "event",
    "source_dataset",
    "midpoint_ms",
    "lambda_mm",
    "usable",
}
REQUIRED_SUMMARY_COLUMNS = {
    "midpoint_ms",
    "median_lambda_mm",
    "cluster_ci_low",
    "cluster_ci_high",
}


def prepare_estimates(path: Path) -> pd.DataFrame:
    estimates = pd.read_csv(path)
    missing = REQUIRED_ESTIMATE_COLUMNS - set(estimates.columns)
    if missing:
        raise ValueError(f"MAIN estimate table is missing {sorted(missing)}")
    usable = estimates.loc[
        estimates["usable"]
        & (estimates["midpoint_ms"] > 0)
        & (estimates["lambda_mm"] > 0)
    ].copy()
    counts = usable.groupby("event").size()
    usable = usable[usable["event"].isin(counts[counts >= 3].index)].copy()
    if usable.empty:
        raise ValueError("no events have at least three usable positive-time lambda fits")
    usable["log_time"] = np.log(usable["midpoint_ms"])
    usable["log_lambda_squared"] = 2 * np.log(usable["lambda_mm"])
    return usable.sort_values(["event", "midpoint_ms"])


def fixed_effect_exponent(estimates: pd.DataFrame) -> tuple[float, float, pd.DataFrame]:
    rows = []
    for event, group in estimates.groupby("event"):
        x = group["log_time"].to_numpy(dtype=float)
        y = group["log_lambda_squared"].to_numpy(dtype=float)
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        rows.append(
            {
                "event": int(event),
                "source_dataset": int(group["source_dataset"].iloc[0]),
                "numerator": float(np.dot(x_centered, y_centered)),
                "denominator": float(np.dot(x_centered, x_centered)),
                "within_total": float(np.dot(y_centered, y_centered)),
            }
        )
    components = pd.DataFrame(rows)
    exponent = float(components["numerator"].sum() / components["denominator"].sum())

    residual_sum = 0.0
    for _, group in estimates.groupby("event"):
        x = group["log_time"].to_numpy(dtype=float)
        y = group["log_lambda_squared"].to_numpy(dtype=float)
        residual = (y - y.mean()) - exponent * (x - x.mean())
        residual_sum += float(np.dot(residual, residual))
    within_total = float(components["within_total"].sum())
    within_r_squared = 1 - residual_sum / within_total if within_total > 0 else np.nan
    return exponent, float(within_r_squared), components


def cluster_bootstrap_interval(
    components: pd.DataFrame, *, seed: int, replicates: int
) -> tuple[float, float]:
    grouped = components.groupby("source_dataset")[["numerator", "denominator"]].sum()
    numerators = grouped["numerator"].to_numpy(dtype=float)
    denominators = grouped["denominator"].to_numpy(dtype=float)
    if len(grouped) < 2:
        raise ValueError("at least two source recordings are required")
    rng = np.random.default_rng(seed)
    slopes = np.empty(replicates)
    for replicate in range(replicates):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        slopes[replicate] = numerators[selected].sum() / denominators[selected].sum()
    return tuple(float(value) for value in np.quantile(slopes, [0.025, 0.975]))


def prepare_summary(path: Path) -> pd.DataFrame:
    summary = pd.read_csv(path)
    missing = REQUIRED_SUMMARY_COLUMNS - set(summary.columns)
    if missing:
        raise ValueError(f"MAIN summary table is missing {sorted(missing)}")
    positive = (
        (summary["midpoint_ms"] > 0)
        & (summary["median_lambda_mm"] > 0)
        & (summary["cluster_ci_low"] > 0)
        & (summary["cluster_ci_high"] > 0)
    )
    summary = summary.loc[positive].copy()
    summary["log_time"] = np.log(summary["midpoint_ms"])
    summary["log_lambda_squared"] = 2 * np.log(summary["median_lambda_mm"])
    summary["log_ci_low"] = 2 * np.log(summary["cluster_ci_low"])
    summary["log_ci_high"] = 2 * np.log(summary["cluster_ci_high"])
    return summary


def make_plot(
    estimates: pd.DataFrame,
    summary: pd.DataFrame,
    exponent: float,
    exponent_interval: tuple[float, float],
    within_r_squared: float,
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(7.4, 5.2))
    event_ids = np.sort(estimates["event"].unique())
    step = max(1, int(np.ceil(len(event_ids) / 60)))
    displayed = set(event_ids[::step])
    for event, group in estimates.groupby("event"):
        if event in displayed:
            axis.plot(
                group["log_time"],
                group["log_lambda_squared"],
                color="0.55",
                linewidth=0.5,
                alpha=0.1,
                zorder=1,
            )

    x = summary["log_time"].to_numpy(dtype=float)
    y = summary["log_lambda_squared"].to_numpy(dtype=float)
    yerr = np.vstack(
        (
            y - summary["log_ci_low"].to_numpy(dtype=float),
            summary["log_ci_high"].to_numpy(dtype=float) - y,
        )
    )
    axis.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o",
        color="tab:purple",
        capsize=3,
        markersize=6,
        label="median $\lambda^2$ (95% recording-cluster bootstrap CI)",
        zorder=3,
    )

    line_x = np.linspace(x.min(), x.max(), 200)
    intercept = float(np.mean(y - exponent * x))
    fitted_line = intercept + exponent * line_x
    axis.plot(
        line_x,
        fitted_line,
        color="tab:purple",
        linewidth=2,
        label=f"event fixed-effect power law ($\\alpha$={exponent:.2f})",
        zorder=2,
    )
    diffusion_intercept = float(np.mean(y - x))
    diffusion_line = diffusion_intercept + line_x
    axis.plot(
        line_x,
        diffusion_line,
        color="black",
        linestyle="--",
        linewidth=1.3,
        alpha=0.75,
        label="ordinary-diffusion reference ($\\alpha=1$)",
    )
    axis.text(
        0.03,
        0.97,
        (
            f"power exponent $\\alpha$ = {exponent:.3f}\n"
            f"recording-bootstrap 95% CI [{exponent_interval[0]:.3f}, {exponent_interval[1]:.3f}]\n"
            f"within-event $R^2$ = {within_r_squared:.2f}"
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "0.8"},
    )
    axis.set(
        xlabel=r"$\ln(t / \mathrm{ms})$",
        ylabel=r"$\ln(\lambda^2 / \mathrm{mm}^2)$",
        title=(
            r"MAIN real events: $\ln(\lambda^2)$ versus $\ln(t)$"
            "\n(assumed unmapped channel: 26)"
        ),
    )
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    visible_values = np.concatenate(
        (
            summary["log_ci_low"].to_numpy(dtype=float),
            summary["log_ci_high"].to_numpy(dtype=float),
            fitted_line,
            diffusion_line,
        )
    )
    axis.set_ylim(float(visible_values.min() - 0.5), float(visible_values.max() + 0.5))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.15, top=0.82)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--estimates",
        default="analysis_results/main_lambda_vs_sqrt_time_estimates.csv",
    )
    parser.add_argument(
        "--summary",
        default="analysis_results/main_lambda_vs_sqrt_time_summary.csv",
    )
    parser.add_argument(
        "--output",
        default="analysis_results/main_log_lambda_squared_vs_log_time.png",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")

    estimates = prepare_estimates(Path(args.estimates))
    summary = prepare_summary(Path(args.summary))
    exponent, within_r_squared, components = fixed_effect_exponent(estimates)
    exponent_interval = cluster_bootstrap_interval(
        components, seed=args.seed, replicates=args.bootstrap_replicates
    )
    output = Path(args.output)
    make_plot(
        estimates,
        summary,
        exponent,
        exponent_interval,
        within_r_squared,
        output,
    )

    regression = pd.DataFrame(
        [
            {
                "usable_events": int(estimates["event"].nunique()),
                "source_datasets": int(estimates["source_dataset"].nunique()),
                "power_exponent_alpha": exponent,
                "cluster_ci_low": exponent_interval[0],
                "cluster_ci_high": exponent_interval[1],
                "within_r_squared": within_r_squared,
                "ordinary_diffusion_reference_alpha": 1.0,
            }
        ]
    )
    stem = output.with_suffix("")
    regression_path = stem.with_name(f"{stem.name}_regression.csv")
    metadata_path = stem.with_name(f"{stem.name}_metadata.json")
    regression.to_csv(regression_path, index=False)
    metadata = {
        "estimate_source": args.estimates,
        "summary_source": args.summary,
        "model": "ln(lambda^2/mm^2) = event_intercept + alpha*ln(t/ms) + error",
        "interpretation": {
            "alpha_1": "ordinary diffusive scale growth, lambda^2 proportional to time",
            "alpha_between_0_and_1": "sublinear/sub-diffusive scale growth",
            "alpha_0": "no systematic scale growth",
        },
        "bootstrap": "source-recording cluster bootstrap",
        "limitations": [
            "A nonzero initial spatial scale can bend a log-log relationship at early times.",
            "The MAIN 27-to-26 channel mapping remains assumed rather than documented.",
            "A fitted power law is a phenomenological diagnostic, not proof of microscopic diffusion.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved {output} and {output.with_suffix('.svg')}")
    print(regression.to_string(index=False))


if __name__ == "__main__":
    main()
