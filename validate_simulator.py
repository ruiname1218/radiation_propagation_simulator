#!/usr/bin/env python3
"""Validate simulated events against known truth and observed FAST summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from scipy.stats import linregress

from analyze_fast import COORDS, fit_radial
from analyze_wavefront import fit_qubit_rise
from simulate_events import elliptical_distance


def window_indices(time_ms: np.ndarray, start: float, end: float) -> np.ndarray:
    return np.flatnonzero((time_ms >= start) & (time_ms < end))


def observed_propagation_parameter(
    errors: np.ndarray, time_ms: np.ndarray, baseline: np.ndarray, truth: pd.Series
) -> tuple[float, float, int]:
    indices = window_indices(time_ms, -0.3, 2.0)
    bin_size = 10
    segment = errors[indices]
    n_bins = len(segment) // bin_size
    counts = segment[: n_bins * bin_size].reshape(n_bins, bin_size, -1).sum(axis=1)
    binned_time_us = (
        time_ms[indices[: n_bins * bin_size]].reshape(n_bins, bin_size).mean(axis=1) * 1000
    )
    arrival = np.full(len(COORDS), np.nan)
    for qubit in range(len(COORDS)):
        fitted, _ = fit_qubit_rise(
            counts[:, qubit], bin_size, binned_time_us, baseline[qubit]
        )
        ceiling, t50_us, width_us = fitted
        if ceiling - baseline[qubit] >= 0.15 and width_us <= 500:
            arrival[qubit] = t50_us
    center = np.asarray([truth.epicenter_row, truth.epicenter_col])
    distance = elliptical_distance(COORDS, center, truth.axis_ratio, truth.angle_degrees)
    power = 1 if truth.propagation_law == "ballistic" else 2
    valid = np.isfinite(arrival)
    if valid.sum() < 5:
        return np.nan, np.nan, int(valid.sum())
    regression = linregress(np.power(distance[valid], power), arrival[valid])
    recovered = 1000 / regression.slope if regression.slope > 0 else np.nan
    return float(recovered), float(regression.rvalue), int(valid.sum())


def propagation_recovery_fields(truth: pd.Series, recovered: float) -> dict[str, float]:
    """Name a recovered propagation parameter with the correct physical units."""
    ballistic = truth.propagation_law == "ballistic"
    true_speed = float(truth.apparent_speed_m_per_s) if ballistic else np.nan
    true_diffusion = (
        float(truth.diffusion_coefficient_mm2_per_ms) if not ballistic else np.nan
    )
    recovered_speed = recovered if ballistic else np.nan
    recovered_diffusion = recovered if not ballistic else np.nan
    return {
        "true_speed_m_per_s": true_speed,
        "recovered_speed_m_per_s": recovered_speed,
        "speed_absolute_error_m_per_s": abs(recovered_speed - true_speed),
        "true_diffusion_coefficient_mm2_per_ms": true_diffusion,
        "recovered_diffusion_coefficient_mm2_per_ms": recovered_diffusion,
        "diffusion_absolute_error_mm2_per_ms": abs(recovered_diffusion - true_diffusion),
    }


def decay_time(total: np.ndarray, time_ms: np.ndarray, peak_index: int, baseline: float) -> float:
    last = min(len(total), peak_index + int(30 / np.median(np.diff(time_ms))))
    x = time_ms[peak_index:last] - time_ms[peak_index]
    y = total[peak_index:last]
    if len(x) < 100:
        return np.nan

    def model(t, amplitude, tau):
        return baseline + amplitude * np.exp(-t / tau)

    try:
        fitted, _ = curve_fit(
            model, x, y, p0=[max(1, y[:100].mean() - baseline), 27],
            bounds=([0, 2], [30, 100]), maxfev=5_000,
        )
        return float(fitted[1])
    except (RuntimeError, ValueError):
        return np.nan


def analyze_event(
    event: int,
    errors: np.ndarray,
    time_ms: np.ndarray,
    stored_baseline: np.ndarray,
    truth: pd.Series,
) -> dict:
    pre = time_ms < 0
    estimated_baseline = errors[pre].mean(axis=0)
    total = errors.sum(axis=1).astype(float)
    smooth_width = max(1, int(round(0.3 / np.median(np.diff(time_ms)))))
    smoothed_total = uniform_filter1d(total, smooth_width, mode="nearest")
    positive = time_ms >= 0
    positive_indices = np.flatnonzero(positive)
    peak_index = int(positive_indices[np.argmax(smoothed_total[positive])])

    early_indices = window_indices(time_ms, 0, 0.3)
    early = errors[early_indices]
    excess = np.maximum(early.mean(axis=0) - estimated_baseline, 0)
    centroid = (
        (excess[:, None] * COORDS).sum(axis=0) / excess.sum()
        if excess.sum() else COORDS.mean(axis=0)
    )
    joint = fit_radial(early.sum(axis=0), len(early), estimated_baseline)
    fitted_center = np.asarray([joint["center_row"], joint["center_col"]])
    true_center = np.asarray([truth.epicenter_row, truth.epicenter_col])

    late_indices = window_indices(time_ms, 10, 20)
    late = errors[late_indices]
    late_fit = fit_radial(
        late.sum(axis=0), len(late), estimated_baseline, center_fixed=fitted_center
    )
    recovered_propagation, arrival_r, arrival_qubits = observed_propagation_parameter(
        errors, time_ms, estimated_baseline, truth
    )
    propagation_fields = propagation_recovery_fields(truth, recovered_propagation)
    return {
        "event": event,
        "epicenter_region": truth.epicenter_region,
        "geometry": truth.geometry,
        "propagation_law": truth.propagation_law,
        "baseline_errors": float(total[pre].mean()),
        "peak_errors_300us": float(smoothed_total[peak_index]),
        "rise_to_peak_ms": float(time_ms[peak_index]),
        "decay_tau_ms": decay_time(total, time_ms, peak_index, float(total[pre].mean())),
        "early_beta_fit": joint["beta"],
        "early_lambda_fit_mm": joint["lambda_mm"],
        "late_beta_fit": late_fit["beta"],
        "late_lambda_fit_mm": late_fit["lambda_mm"],
        "centroid_error_mm": float(np.linalg.norm(centroid - true_center)),
        "mle_epicenter_error_mm": float(np.linalg.norm(fitted_center - true_center)),
        **propagation_fields,
        "arrival_distance_r": arrival_r,
        "arrival_qubits": arrival_qubits,
        "true_initial_beta": truth.initial_beta,
        "true_late_beta": truth.late_beta,
        "true_decay_tau_ms": truth.decay_time_ms,
        "baseline_estimation_mae": float(np.mean(np.abs(estimated_baseline - stored_baseline))),
    }


def real_comparison(recovery: pd.DataFrame, real_dir: Path) -> pd.DataFrame:
    real_summary = pd.read_csv(real_dir / "fast_event_summary.csv")
    real_parameters = pd.read_csv(real_dir / "stretched_parameters_over_time.csv")
    real = {
        "baseline_errors": real_summary["baseline_errors"].to_numpy(),
        "peak_errors_300us": real_summary["peak_errors_300us"].to_numpy(),
        "rise_to_peak_ms": real_summary["rise_to_peak_ms"].to_numpy(),
        "early_beta_fit": real_parameters[np.isclose(real_parameters.midpoint_ms, 0.15)]["beta"].to_numpy(),
        "early_lambda_fit_mm": real_parameters[np.isclose(real_parameters.midpoint_ms, 0.15)]["lambda_mm"].to_numpy(),
        "late_beta_fit": real_parameters[np.isclose(real_parameters.midpoint_ms, 15.0)]["beta"].to_numpy(),
        "late_lambda_fit_mm": real_parameters[np.isclose(real_parameters.midpoint_ms, 15.0)]["lambda_mm"].to_numpy(),
    }
    rows = []
    for metric, observed in real.items():
        simulated = recovery[metric].dropna()
        lower, median, upper = simulated.quantile([0.05, 0.5, 0.95])
        rows.append(
            {
                "metric": metric,
                "real_min": observed.min(),
                "real_median": np.median(observed),
                "real_max": observed.max(),
                "simulation_q05": lower,
                "simulation_median": median,
                "simulation_q95": upper,
                "real_values_inside_simulation_90pct": int(np.sum((observed >= lower) & (observed <= upper))),
                "real_value_count": len(observed),
            }
        )
    return pd.DataFrame(rows)


def plot_validation(output: Path, recovery: pd.DataFrame, comparison: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    pairs = [
        ("true_speed_m_per_s", "recovered_speed_m_per_s", "speed (m/s)"),
        ("true_initial_beta", "early_beta_fit", "initial beta"),
        ("true_late_beta", "late_beta_fit", "late beta"),
        ("true_decay_tau_ms", "decay_tau_ms", "decay time (ms)"),
    ]
    for axis, (truth, estimate, label) in zip(axes.flat[:4], pairs):
        for region, group in recovery.groupby("epicenter_region"):
            axis.scatter(group[truth], group[estimate], s=25, alpha=0.75, label=region)
        values = pd.concat([recovery[truth], recovery[estimate]]).dropna()
        limits = [values.min(), values.max()]
        axis.plot(limits, limits, color="black", ls="--", lw=1)
        axis.set(xlabel=f"true {label}", ylabel=f"recovered {label}")
    axes.flat[0].legend(frameon=False)

    axes.flat[4].boxplot(
        [group.centroid_error_mm for _, group in recovery.groupby("epicenter_region")],
        tick_labels=[name for name, _ in recovery.groupby("epicenter_region")],
    )
    axes.flat[4].set(ylabel="centroid error (mm)", title="Known epicenter recovery")
    axes.flat[5].axis("off")
    text = "Real values inside simulated 90% interval\n" + "\n".join(
        f"{row.metric}: {row.real_values_inside_simulation_90pct}/{row.real_value_count}"
        for row in comparison.itertuples()
    )
    axes.flat[5].text(0, 1, text, va="top", family="monospace")
    fig.savefig(output / "simulator_validation.png", dpi=180)
    plt.close(fig)


def plot_examples(output: Path, observations: np.ndarray, time_ms: np.ndarray, truth: pd.DataFrame) -> None:
    count = min(3, len(observations))
    fig, axes = plt.subplots(count, 5, figsize=(16, 3.2 * count), squeeze=False, constrained_layout=True)
    windows = [(-0.4, -0.1), (0, 0.3), (1.2, 1.5), (10, 10.3)]
    for event in range(count):
        total = observations[event].sum(axis=1)
        axes[event, 0].plot(time_ms, uniform_filter1d(total.astype(float), 100), lw=0.8)
        axes[event, 0].set_xlim(-1, 35)
        axes[event, 0].set(
            xlabel="time (ms)", ylabel="simultaneous errors",
            title=f"event {event}: {truth.iloc[event].geometry}/{truth.iloc[event].propagation_law}",
        )
        for axis, (start, end) in zip(axes[event, 1:], windows):
            probability = observations[event, window_indices(time_ms, start, end)].mean(axis=0)
            image = axis.scatter(
                COORDS[:, 1], COORDS[:, 0], c=probability, marker="s", s=170,
                vmin=0, vmax=1, cmap="inferno", edgecolor="white", linewidth=0.4,
            )
            axis.scatter(
                truth.iloc[event].epicenter_col, truth.iloc[event].epicenter_row,
                marker="x", s=70, color="cyan", linewidth=2,
            )
            axis.invert_yaxis()
            axis.set_aspect("equal")
            axis.set(title=f"{start:g} to {end:g} ms", xlabel="column", ylabel="row")
    fig.colorbar(image, ax=axes[:, 1:], label="observed error rate", shrink=0.75)
    fig.savefig(output / "simulated_event_examples.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", default="simulation_results")
    parser.add_argument("--real-results", default="analysis_results")
    args = parser.parse_args()
    simulation = Path(args.simulation)
    archive = np.load(simulation / "simulated_events.npz")
    truth = pd.read_csv(simulation / "true_parameters.csv")
    recovery = pd.DataFrame(
        [
            analyze_event(i, archive["observations"][i], archive["time_ms"], archive["baselines"][i], truth.iloc[i])
            for i in range(len(truth))
        ]
    )
    recovery.to_csv(simulation / "parameter_recovery.csv", index=False)
    comparison = real_comparison(recovery, Path(args.real_results))
    comparison.to_csv(simulation / "real_data_comparison.csv", index=False)
    summary = recovery.groupby("epicenter_region").agg(
        events=("event", "count"),
        centroid_error_median_mm=("centroid_error_mm", "median"),
        mle_error_median_mm=("mle_epicenter_error_mm", "median"),
        speed_mae_m_per_s=("speed_absolute_error_m_per_s", "mean"),
        diffusion_mae_mm2_per_ms=("diffusion_absolute_error_mm2_per_ms", "mean"),
    )
    summary.to_csv(simulation / "recovery_summary.csv")
    plot_validation(simulation, recovery, comparison)
    plot_examples(simulation, archive["observations"], archive["time_ms"], truth)
    print(summary.to_string())
    print("\nReal-data posterior-predictive check:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
