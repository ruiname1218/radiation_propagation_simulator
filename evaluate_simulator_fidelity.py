#!/usr/bin/env python3
"""Compare simulated events with real FAST events in summary and feature space."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from analyze_fast import load_fast


TEMPORAL_EDGES_MS = np.arange(-0.3, 20.1 + 1e-9, 0.3)
SPATIAL_WINDOWS_MS = [(0, 0.3), (1.2, 1.5), (10.0, 10.3)]


def compact_features(observations: np.ndarray, relative_time_ms: np.ndarray) -> dict[str, np.ndarray]:
    temporal = []
    total_rate = observations.mean(axis=1)
    for start, end in zip(TEMPORAL_EDGES_MS[:-1], TEMPORAL_EDGES_MS[1:]):
        selected = (relative_time_ms >= start) & (relative_time_ms < end)
        temporal.append(total_rate[selected].mean() if selected.any() else np.nan)
    spatial = []
    baseline_selected = relative_time_ms < 0
    baseline = observations[baseline_selected].mean(axis=0)
    spatial_excess = []
    for start, end in SPATIAL_WINDOWS_MS:
        selected = (relative_time_ms >= start) & (relative_time_ms < end)
        snapshot = observations[selected].mean(axis=0)
        spatial.extend(snapshot)
        spatial_excess.extend(snapshot - baseline)
    return {
        "temporal": np.asarray(temporal),
        "spatial_raw": np.asarray(spatial),
        "spatial_excess": np.asarray(spatial_excess),
    }


def pca_whiten(simulated: np.ndarray, real: np.ndarray, max_components: int = 12):
    mean = simulated.mean(axis=0)
    scale = simulated.std(axis=0, ddof=1)
    scale[scale < 1e-4] = 1e-4
    standardized = (simulated - mean) / scale
    real_standardized = (real - mean) / scale
    _, singular, vt = np.linalg.svd(standardized, full_matrices=False)
    variance = singular**2
    cumulative = np.cumsum(variance) / variance.sum()
    components = min(max_components, int(np.searchsorted(cumulative, 0.90) + 1))
    basis = vt[:components]
    eigen_scale = singular[:components] / np.sqrt(max(1, len(simulated) - 1))
    simulated_scores = standardized @ basis.T / eigen_scale
    real_scores = real_standardized @ basis.T / eigen_scale
    return simulated_scores, real_scores, components, float(cumulative[components - 1])


def knn_outlier_test(simulated: np.ndarray, real: np.ndarray, k: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    sim_distance = cdist(simulated, simulated)
    np.fill_diagonal(sim_distance, np.inf)
    reference = np.partition(sim_distance, k - 1, axis=1)[:, k - 1]
    real_distance = cdist(real, simulated)
    kth = np.partition(real_distance, k - 1, axis=1)[:, k - 1]
    nearest = np.argmin(real_distance, axis=1)
    rows = []
    for event in range(len(real)):
        percentile = 100 * (1 + np.count_nonzero(reference <= kth[event])) / (1 + len(reference))
        rows.append(
            {
                "real_event": event,
                "k": k,
                "kth_neighbor_distance": kth[event],
                "simulation_reference_median": np.median(reference),
                "outlier_percentile": percentile,
                "outside_simulation_95pct": percentile > 95,
                "nearest_simulated_event": int(nearest[event]),
            }
        )
    return pd.DataFrame(rows), nearest


def raw_rmse_test(simulated: np.ndarray, real: np.ndarray, k: int = 5) -> pd.DataFrame:
    scale = np.sqrt(simulated.shape[1])
    sim_distance = cdist(simulated, simulated) / scale
    np.fill_diagonal(sim_distance, np.inf)
    reference = np.partition(sim_distance, k - 1, axis=1)[:, k - 1]
    real_distance = cdist(real, simulated) / scale
    kth = np.partition(real_distance, k - 1, axis=1)[:, k - 1]
    nearest = real_distance.min(axis=1)
    rows = []
    for event in range(len(real)):
        percentile = 100 * (1 + np.count_nonzero(reference <= kth[event])) / (1 + len(reference))
        rows.append(
            {
                "real_event": event,
                "k": k,
                "nearest_rmse": nearest[event],
                "kth_neighbor_rmse": kth[event],
                "simulation_kth_rmse_median": np.median(reference),
                "simulation_kth_rmse_q95": np.quantile(reference, 0.95),
                "outlier_percentile": percentile,
                "outside_simulation_95pct": percentile > 95,
            }
        )
    return pd.DataFrame(rows)


def load_real_features(real_input: Path, summary_path: Path) -> dict[str, np.ndarray]:
    summary = pd.read_csv(summary_path)
    features = {"temporal": [], "spatial_raw": [], "spatial_excess": []}
    paths = sorted(real_input.glob("FAST_DATASET_*.csv"))
    for event, path in enumerate(paths):
        errors = load_fast(path)
        onset = int(summary.loc[summary.event == event, "onset_cycle"].iloc[0])
        relative_time = (np.arange(len(errors)) - onset) * 0.003
        event_features = compact_features(errors, relative_time)
        for name in features:
            features[name].append(event_features[name])
    return {name: np.asarray(values) for name, values in features.items()}


def load_simulated_features(simulation: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    archive = np.load(simulation / "simulated_events.npz")
    observations = archive["observations"]
    time_ms = archive["time_ms"]
    features = {"temporal": [], "spatial_raw": [], "spatial_excess": []}
    for event in observations:
        event_features = compact_features(event, time_ms)
        for name in features:
            features[name].append(event_features[name])
    return {name: np.asarray(values) for name, values in features.items()}, observations, time_ms


def summary_comparison(real_results: Path, simulation: Path) -> pd.DataFrame:
    real_summary = pd.read_csv(real_results / "fast_event_summary.csv")
    real_parameters = pd.read_csv(real_results / "stretched_parameters_over_time.csv")
    recovery_path = simulation / "parameter_recovery.csv"
    if not recovery_path.exists():
        return pd.DataFrame()
    simulated = pd.read_csv(recovery_path)
    observed = {
        "baseline_errors": real_summary.baseline_errors.to_numpy(),
        "peak_errors_300us": real_summary.peak_errors_300us.to_numpy(),
        "rise_to_peak_ms": real_summary.rise_to_peak_ms.to_numpy(),
        "early_beta_fit": real_parameters[np.isclose(real_parameters.midpoint_ms, 0.15)].beta.to_numpy(),
        "early_lambda_fit_mm": real_parameters[np.isclose(real_parameters.midpoint_ms, 0.15)].lambda_mm.to_numpy(),
        "late_beta_fit": real_parameters[np.isclose(real_parameters.midpoint_ms, 15)].beta.to_numpy(),
        "late_lambda_fit_mm": real_parameters[np.isclose(real_parameters.midpoint_ms, 15)].lambda_mm.to_numpy(),
    }
    rows = []
    for metric, values in observed.items():
        distribution = simulated[metric].dropna().to_numpy()
        q05, q50, q95 = np.quantile(distribution, [0.05, 0.5, 0.95])
        for event, value in enumerate(values):
            percentile = 100 * (1 + np.count_nonzero(distribution <= value)) / (1 + len(distribution))
            robust_z = (value - q50) / max((q95 - q05) / 3.29, 1e-8)
            rows.append(
                {
                    "metric": metric,
                    "real_event": event,
                    "real_value": value,
                    "simulation_q05": q05,
                    "simulation_median": q50,
                    "simulation_q95": q95,
                    "simulation_percentile": percentile,
                    "robust_z": robust_z,
                    "inside_simulation_90pct": q05 <= value <= q95,
                }
            )
    return pd.DataFrame(rows)


def plot_fidelity(
    output: Path,
    simulated: dict[str, np.ndarray],
    real: dict[str, np.ndarray],
    nearest: np.ndarray,
    results: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    time_mid = (TEMPORAL_EDGES_MS[:-1] + TEMPORAL_EDGES_MS[1:]) / 2
    lower, median, upper = np.quantile(simulated["temporal"], [0.05, 0.5, 0.95], axis=0)
    axes[0, 0].fill_between(time_mid, lower, upper, alpha=0.25, label="simulation 5–95%")
    axes[0, 0].plot(time_mid, median, color="black", label="simulation median")
    for event in range(len(real["temporal"])):
        axes[0, 0].plot(time_mid, real["temporal"][event], label=f"real {event}")
    axes[0, 0].set(xlabel="time from onset (ms)", ylabel="error fraction", title="Temporal profile")
    axes[0, 0].legend(frameon=False, fontsize=8)

    for event in range(3):
        axes[0, event].set_title(axes[0, event].get_title())
    for event in range(min(3, len(real["temporal"]))):
        axis = axes[1, event]
        axis.plot(time_mid, real["temporal"][event], label="real", lw=2)
        axis.plot(time_mid, simulated["temporal"][nearest[event]], label=f"nearest sim {nearest[event]}")
        axis.set(xlabel="time (ms)", ylabel="error fraction", title=f"Real event {event}: nearest simulation")
        axis.legend(frameon=False)

    pivot = results.pivot(index="real_event", columns="feature_group", values="outlier_percentile")
    axes[0, 1].imshow(pivot.to_numpy(), vmin=0, vmax=100, cmap="viridis", aspect="auto")
    axes[0, 1].set_xticks(range(len(pivot.columns)), pivot.columns, rotation=30)
    axes[0, 1].set_yticks(range(len(pivot.index)), [f"real {x}" for x in pivot.index])
    axes[0, 1].set_title("kNN outlier percentile")
    for row in range(len(pivot.index)):
        for column in range(len(pivot.columns)):
            axes[0, 1].text(column, row, f"{pivot.iloc[row, column]:.0f}", ha="center", va="center", color="white")

    spatial_rmse = []
    for event in range(len(real["spatial_excess"])):
        spatial_rmse.append(np.sqrt(np.mean((real["spatial_excess"][event] - simulated["spatial_excess"][nearest[event]]) ** 2)))
    axes[0, 2].bar(range(len(spatial_rmse)), spatial_rmse)
    axes[0, 2].set(xticks=range(len(spatial_rmse)), xlabel="real event", ylabel="probability RMSE", title="Nearest-simulation spatial RMSE")
    fig.savefig(output / "fidelity_evaluation.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", default="simulation_results")
    parser.add_argument("--real-input", default="extracted/FAST_DATASETS")
    parser.add_argument("--real-results", default="analysis_results")
    args = parser.parse_args()
    simulation, real_results = Path(args.simulation), Path(args.real_results)
    simulated, _, _ = load_simulated_features(simulation)
    real = load_real_features(Path(args.real_input), real_results / "fast_event_summary.csv")

    rows, raw_rows, nearest_by_group = [], [], {}
    for group in ("temporal", "spatial_raw", "spatial_excess"):
        sim_scores, real_scores, components, variance = pca_whiten(simulated[group], real[group])
        result, nearest = knn_outlier_test(sim_scores, real_scores)
        result["feature_group"] = group
        result["pca_components"] = components
        result["pca_variance_explained"] = variance
        rows.append(result)
        raw_result = raw_rmse_test(simulated[group], real[group])
        raw_result["feature_group"] = group
        raw_rows.append(raw_result)
        nearest_by_group[group] = nearest
    combined_sim = np.c_[simulated["temporal"], simulated["spatial_excess"]]
    combined_real = np.c_[real["temporal"], real["spatial_excess"]]
    sim_scores, real_scores, components, variance = pca_whiten(combined_sim, combined_real)
    result, combined_nearest = knn_outlier_test(sim_scores, real_scores)
    result["feature_group"] = "combined"
    result["pca_components"] = components
    result["pca_variance_explained"] = variance
    rows.append(result)
    raw_result = raw_rmse_test(combined_sim, combined_real)
    raw_result["feature_group"] = "combined"
    raw_rows.append(raw_result)
    fidelity = pd.concat(rows, ignore_index=True)
    fidelity.to_csv(simulation / "fidelity_knn.csv", index=False)
    raw_fidelity = pd.concat(raw_rows, ignore_index=True)
    raw_fidelity.to_csv(simulation / "fidelity_raw_rmse.csv", index=False)

    summaries = summary_comparison(real_results, simulation)
    if len(summaries):
        summaries.to_csv(simulation / "fidelity_summary_metrics.csv", index=False)
    plot_fidelity(simulation, simulated, real, combined_nearest, fidelity)

    report = {
        "evaluation_type": "in-sample posterior predictive check",
        "real_event_count": len(real["temporal"]),
        "simulated_event_count": len(simulated["temporal"]),
        "real_events_outside_95pct_by_group": {
            group: int(values.outside_simulation_95pct.sum())
            for group, values in fidelity.groupby("feature_group")
        },
        "real_events_outside_95pct_by_raw_rmse": {
            group: int(values.outside_simulation_95pct.sum())
            for group, values in raw_fidelity.groupby("feature_group")
        },
        "all_summary_values_inside_simulation_90pct": bool(len(summaries) and summaries.inside_simulation_90pct.all()),
        "important_limit": "The simulator ranges were calibrated after inspecting these same three real events; this is not independent validation.",
    }
    (simulation / "fidelity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(fidelity.to_string(index=False))
    print("\nRaw-feature RMSE test:\n", raw_fidelity.to_string(index=False))
    print("\n", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
