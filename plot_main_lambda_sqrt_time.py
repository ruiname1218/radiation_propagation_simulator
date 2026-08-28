#!/usr/bin/env python3
"""Estimate MAIN spatial lambda over time and plot it against sqrt(time).

MAIN contains 27 measured channels but only 26 published coordinates.  The
primary result follows the repository's audited convention of excluding
zero-based channel 26.  Alternative exclusions are reported as a mapping
sensitivity analysis and must not be mistaken for resolved channel identity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_fast import COORDS, fit_radial
from evaluate_fast_spatial_on_main import mapped_main_observations


WINDOWS_MS = (
    (0.0, 0.5),
    (0.5, 1.5),
    (1.5, 3.0),
    (3.0, 5.0),
    (5.0, 10.0),
    (10.0, 20.0),
)


def estimate_main_lambda(
    observations: np.ndarray,
    time_ms: np.ndarray,
    dataset_ids: np.ndarray,
    *,
    excluded_channel: int,
) -> pd.DataFrame:
    mapped = mapped_main_observations(observations, excluded_channel)
    time_ms = np.asarray(time_ms, dtype=float)
    dataset_ids = np.asarray(dataset_ids)
    if time_ms.ndim != 1 or mapped.shape[1] != len(time_ms):
        raise ValueError("MAIN time axis does not match the event windows")
    if dataset_ids.shape != (len(mapped),):
        raise ValueError("source_dataset must have one value per MAIN event")

    baseline_mask = time_ms < -3.0
    source_mask = (time_ms >= 0.0) & (time_ms < 5.0)
    if baseline_mask.sum() < 10 or source_mask.sum() < 2:
        raise ValueError("MAIN windows do not contain enough baseline/source samples")

    rows: list[dict] = []
    for event_id, event in enumerate(mapped):
        baseline = event[baseline_mask].mean(axis=0)
        source_fit = fit_radial(
            event[source_mask].sum(axis=0), int(source_mask.sum()), baseline
        )
        source = np.asarray([source_fit["center_row"], source_fit["center_col"]])
        source_center_boundary = bool(
            source[0] <= 0.001
            or source[0] >= 9.999
            or source[1] <= 0.001
            or source[1] >= 10.999
        )
        for window_index, (start_ms, end_ms) in enumerate(WINDOWS_MS):
            selected = (time_ms >= start_ms) & (time_ms < end_ms)
            if not selected.any():
                raise ValueError(f"no MAIN samples in {start_ms}-{end_ms} ms")
            snapshot = event[selected].mean(axis=0)
            positive_excess = np.maximum(snapshot - baseline, 0.0)
            fit = fit_radial(
                event[selected].sum(axis=0),
                int(selected.sum()),
                baseline,
                center_fixed=source,
            )
            parameter_boundary = bool(
                fit["lambda_mm"] <= 0.051
                or fit["lambda_mm"] >= 19.9
                or fit["beta"] <= 0.151
                or fit["beta"] >= 3.99
            )
            usable = bool(
                source_fit["converged"]
                and not source_center_boundary
                and fit["converged"]
                and not parameter_boundary
                and positive_excess.mean() >= 0.005
            )
            midpoint_ms = (start_ms + end_ms) / 2
            rows.append(
                {
                    "event": event_id,
                    "source_dataset": int(dataset_ids[event_id]),
                    "excluded_channel": excluded_channel,
                    "window": window_index,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "midpoint_ms": midpoint_ms,
                    "sqrt_time_ms": float(np.sqrt(midpoint_ms)),
                    "samples": int(selected.sum()),
                    "baseline_mean": float(baseline.mean()),
                    "mean_positive_excess": float(positive_excess.mean()),
                    "source_center_row": float(source[0]),
                    "source_center_col": float(source[1]),
                    "source_fit_converged": bool(source_fit["converged"]),
                    "source_center_boundary": source_center_boundary,
                    "parameter_boundary": parameter_boundary,
                    "usable": usable,
                    **fit,
                }
            )
    return pd.DataFrame(rows)


def fixed_effect_slope(estimates: pd.DataFrame) -> tuple[float, float, int]:
    usable = estimates.loc[estimates["usable"]].copy()
    counts = usable.groupby("event").size()
    usable = usable[usable["event"].isin(counts[counts >= 3].index)]
    if usable.empty:
        return np.nan, np.nan, 0
    x_centered = usable["sqrt_time_ms"] - usable.groupby("event")[
        "sqrt_time_ms"
    ].transform("mean")
    y_centered = usable["lambda_mm"] - usable.groupby("event")["lambda_mm"].transform(
        "mean"
    )
    denominator = float(np.dot(x_centered, x_centered))
    slope = float(np.dot(x_centered, y_centered) / denominator)
    residual = y_centered - slope * x_centered
    total = float(np.dot(y_centered, y_centered))
    within_r_squared = float(1 - np.dot(residual, residual) / total) if total > 0 else np.nan
    return slope, within_r_squared, int(usable["event"].nunique())


def cluster_bootstrap(
    estimates: pd.DataFrame, *, seed: int, replicates: int
) -> tuple[pd.DataFrame, tuple[float, float]]:
    usable = estimates.loc[estimates["usable"]].copy()
    datasets = np.sort(usable["source_dataset"].unique())
    if len(datasets) < 2:
        raise ValueError("at least two MAIN recordings are required for cluster bootstrap")
    by_dataset = {dataset: usable[usable["source_dataset"] == dataset] for dataset in datasets}
    rng = np.random.default_rng(seed)
    window_bootstrap = np.empty((replicates, len(WINDOWS_MS)), dtype=float)
    slope_bootstrap = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        selected = rng.choice(datasets, size=len(datasets), replace=True)
        sampled_parts = []
        for copy_index, dataset in enumerate(selected):
            part = by_dataset[dataset].copy()
            # Repeated recordings must remain distinct fixed-effect clusters/events.
            part["event"] = part["event"].astype(str) + f"_{copy_index}"
            sampled_parts.append(part)
        sample = pd.concat(sampled_parts, ignore_index=True)
        medians = sample.groupby("window")["lambda_mm"].median()
        window_bootstrap[replicate] = [medians.get(index, np.nan) for index in range(len(WINDOWS_MS))]
        slope_bootstrap[replicate] = fixed_effect_slope(sample)[0]

    rows = []
    for window_index, (start_ms, end_ms) in enumerate(WINDOWS_MS):
        group = usable[usable["window"] == window_index]
        bootstrap_values = window_bootstrap[:, window_index]
        bootstrap_values = bootstrap_values[np.isfinite(bootstrap_values)]
        low, high = (
            np.quantile(bootstrap_values, [0.025, 0.975])
            if len(bootstrap_values)
            else (np.nan, np.nan)
        )
        rows.append(
            {
                "window": window_index,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "midpoint_ms": (start_ms + end_ms) / 2,
                "sqrt_time_ms": float(np.sqrt((start_ms + end_ms) / 2)),
                "usable_events": int(group["event"].nunique()),
                "source_datasets": int(group["source_dataset"].nunique()),
                "median_lambda_mm": (
                    float(group["lambda_mm"].median()) if len(group) else np.nan
                ),
                "cluster_ci_low": float(low),
                "cluster_ci_high": float(high),
            }
        )
    finite_slopes = slope_bootstrap[np.isfinite(slope_bootstrap)]
    slope_interval = tuple(float(value) for value in np.quantile(finite_slopes, [0.025, 0.975]))
    return pd.DataFrame(rows), slope_interval


def plot_main(
    estimates: pd.DataFrame,
    summary: pd.DataFrame,
    slope: float,
    within_r_squared: float,
    slope_interval: tuple[float, float],
    output: Path,
    excluded_channel: int,
) -> None:
    fig, axis = plt.subplots(figsize=(7.4, 5.2))
    usable = estimates.loc[estimates["usable"]]
    event_ids = np.sort(usable["event"].unique())
    trajectory_step = max(1, int(np.ceil(len(event_ids) / 60)))
    displayed_events = set(event_ids[::trajectory_step])
    for event, group in usable.groupby("event"):
        if event not in displayed_events:
            continue
        axis.plot(
            group["sqrt_time_ms"],
            group["lambda_mm"],
            color="0.55",
            linewidth=0.45,
            alpha=0.08,
            zorder=1,
        )
    x = summary["sqrt_time_ms"].to_numpy()
    y = summary["median_lambda_mm"].to_numpy()
    yerr = np.vstack(
        (
            y - summary["cluster_ci_low"].to_numpy(),
            summary["cluster_ci_high"].to_numpy() - y,
        )
    )
    axis.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o-",
        color="tab:purple",
        linewidth=2,
        markersize=6,
        capsize=3,
        label="median across events (95% recording-cluster bootstrap CI)",
        zorder=3,
    )
    axis.set(
        xlabel=r"Square root of time from onset, $\sqrt{t}$ ($\sqrt{\mathrm{ms}}$)",
        ylabel=r"Fitted spatial scale, $\lambda$ (mm)",
        title=(
            r"MAIN real events: $\lambda$ versus $\sqrt{t}$"
            f"\n(assumed unmapped channel: {excluded_channel})"
        ),
    )
    axis.text(
        0.03,
        0.97,
        (
            f"event fixed-effect slope = {slope:.3f} mm/$\\sqrt{{ms}}$\n"
            f"recording-bootstrap 95% CI [{slope_interval[0]:.3f}, {slope_interval[1]:.3f}]\n"
            f"within-event $R^2$ = {within_r_squared:.2f}"
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"},
    )
    axis.set_xlim(left=0)
    axis.set_ylim(0, max(8.0, float(summary["cluster_ci_high"].max()) * 1.3))
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.16, top=0.82)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--output", default="analysis_results/main_lambda_vs_sqrt_time.png")
    parser.add_argument("--excluded-channel", type=int, default=26)
    parser.add_argument(
        "--sensitivity-exclusions",
        type=int,
        nargs="*",
        default=[0, 13],
        help="additional zero-based channels to exclude in mapping sensitivity checks",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")

    archive = np.load(args.input)
    required = {"observations", "time_ms", "source_dataset"}
    missing = required - set(archive.files)
    if missing:
        raise ValueError(f"MAIN event archive is missing {sorted(missing)}")
    observations = archive["observations"]
    time_ms = archive["time_ms"]
    dataset_ids = archive["source_dataset"]

    primary = estimate_main_lambda(
        observations,
        time_ms,
        dataset_ids,
        excluded_channel=args.excluded_channel,
    )
    summary, slope_interval = cluster_bootstrap(
        primary, seed=args.seed, replicates=args.bootstrap_replicates
    )
    slope, within_r_squared, slope_events = fixed_effect_slope(primary)
    output = Path(args.output)
    plot_main(
        primary,
        summary,
        slope,
        within_r_squared,
        slope_interval,
        output,
        args.excluded_channel,
    )

    stem = output.with_suffix("")
    estimates_path = stem.with_name(f"{stem.name}_estimates.csv")
    summary_path = stem.with_name(f"{stem.name}_summary.csv")
    sensitivity_path = stem.with_name(f"{stem.name}_mapping_sensitivity.csv")
    metadata_path = stem.with_name(f"{stem.name}_metadata.json")
    primary.to_csv(estimates_path, index=False)
    summary.to_csv(summary_path, index=False)

    sensitivity_rows = []
    exclusions = list(dict.fromkeys([args.excluded_channel, *args.sensitivity_exclusions]))
    for excluded_channel in exclusions:
        estimates = (
            primary
            if excluded_channel == args.excluded_channel
            else estimate_main_lambda(
                observations,
                time_ms,
                dataset_ids,
                excluded_channel=excluded_channel,
            )
        )
        channel_slope, channel_r_squared, channel_events = fixed_effect_slope(estimates)
        sensitivity_rows.append(
            {
                "excluded_channel": excluded_channel,
                "usable_estimates": int(estimates["usable"].sum()),
                "usable_events": channel_events,
                "fixed_effect_slope_mm_per_sqrt_ms": channel_slope,
                "within_r_squared": channel_r_squared,
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(sensitivity_path, index=False)

    metadata = {
        "source": args.input,
        "events": int(len(observations)),
        "source_recordings": int(len(np.unique(dataset_ids))),
        "sampling_interval_ms": float(np.median(np.diff(time_ms))),
        "primary_excluded_channel_zero_based": args.excluded_channel,
        "coordinate_status": "assumed mapping; one of 27 MAIN channels has no published coordinate",
        "spatial_model": "p=p0+(1-p0)*A*exp(-(r/lambda)^beta)",
        "source_center": "fitted per event from 0-5 ms, then fixed across time windows",
        "quality_filter": "converged fits with no source/lambda/beta boundary solution and mean positive excess >= 0.005",
        "aggregation": "event median with 95% recording-cluster bootstrap interval",
        "trend": {
            "model": "event fixed intercepts with common lambda-versus-sqrt(time) slope",
            "slope_mm_per_sqrt_ms": slope,
            "slope_cluster_bootstrap_95pct": list(slope_interval),
            "within_r_squared": within_r_squared,
            "usable_events": slope_events,
        },
        "limitations": [
            "The 27-to-26 MAIN channel mapping is not documented; the primary result assumes channel 26 is extra.",
            "Mapping sensitivity checks use representative exclusions 0 and 13, not all 27 possibilities.",
            "MAIN's 0.1 ms sampling is suitable for slow spatial-scale evolution, not FAST wavefront-speed recovery.",
            "Linearity in sqrt(time) is a diffusion diagnostic, not proof of microscopic diffusion.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved {output} and {output.with_suffix('.svg')}")
    print(summary.to_string(index=False))
    print(sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
