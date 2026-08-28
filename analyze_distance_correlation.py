#!/usr/bin/env python3
"""Measure distance-dependent two-qubit error correlations in MAIN and simulation.

Model selection uses MAIN calibration recordings only. Confidence intervals
resample complete source recordings, not individual events or time samples.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from analyze_fast import COORDS
from simulate_events import load_config, simulate


DISTANCE_EDGES_MM = np.asarray([0.0, 1.1, 1.6, 2.3, 3.2, 4.5, 10.0])
WINDOWS_MS = {
    "baseline_-20_-3": (-20.0, -3.0),
    "onset_0_0.5": (0.0, 0.5),
    "early_0.5_1.5": (0.5, 1.5),
    "mid_1.5_3": (1.5, 3.0),
    "recovery_3_5": (3.0, 5.0),
    "late_5_10": (5.0, 10.0),
    "post_0_10": (0.0, 10.0),
}
POST_WINDOWS = [name for name in WINDOWS_MS if not name.startswith("baseline")]
MODEL_COMPLEXITY = {"constant": 0, "gaussian": 1, "exponential": 1, "stretched": 2}


def binary_connected_correlation(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return connected covariance and Pearson correlation for binary samples."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2:
        raise ValueError("samples must have shape (observations, qubits)")
    if len(samples) < 2:
        raise ValueError("at least two observations are required")
    probability = samples.mean(axis=0)
    joint = samples.T @ samples / len(samples)
    covariance = joint - np.outer(probability, probability)
    variance = probability * (1.0 - probability)
    denominator = np.sqrt(np.outer(variance, variance))
    correlation = np.divide(
        covariance,
        denominator,
        out=np.full_like(covariance, np.nan),
        where=denominator > 1e-12,
    )
    return covariance, correlation


def distance_binned_correlation(
    observations: np.ndarray,
    time_ms: np.ndarray,
    start_ms: float,
    end_ms: float,
) -> pd.DataFrame:
    selected = (time_ms >= start_ms) & (time_ms < end_ms)
    if not selected.any():
        raise ValueError(f"no samples in time window {start_ms} to {end_ms} ms")
    samples = observations[:, selected, :].reshape(-1, observations.shape[-1])
    covariance, correlation = binary_connected_correlation(samples)
    upper = np.triu_indices(observations.shape[-1], 1)
    pair_distance = np.linalg.norm(
        COORDS[:, None, :] - COORDS[None, :, :], axis=2
    )[upper]
    pair_covariance = covariance[upper]
    pair_correlation = correlation[upper]
    rows = []
    for bin_index, (low, high) in enumerate(
        zip(DISTANCE_EDGES_MM[:-1], DISTANCE_EDGES_MM[1:])
    ):
        in_bin = (
            (pair_distance >= low)
            & (pair_distance < high)
            & np.isfinite(pair_correlation)
        )
        rows.append(
            {
                "distance_bin": bin_index,
                "distance_low_mm": low,
                "distance_high_mm": high,
                "distance_mean_mm": float(pair_distance[in_bin].mean()),
                "pair_count": int(in_bin.sum()),
                "sample_count": int(len(samples)),
                "connected_covariance": float(pair_covariance[in_bin].mean()),
                "pearson_correlation": float(pair_correlation[in_bin].mean()),
                "pair_correlation_sd": float(pair_correlation[in_bin].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def curve_value(model: str, distance: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    if model == "constant":
        return np.full_like(distance, parameters[0], dtype=float)
    offset, amplitude, length = parameters[:3]
    if model == "gaussian":
        return offset + amplitude * np.exp(-0.5 * np.square(distance / length))
    if model == "exponential":
        return offset + amplitude * np.exp(-distance / length)
    if model == "stretched":
        alpha = parameters[3]
        return offset + amplitude * np.exp(-np.power(distance / length, alpha))
    raise ValueError(f"unknown correlation model: {model}")


def fit_curve(model: str, curve: pd.DataFrame) -> dict[str, float]:
    valid = np.isfinite(curve.pearson_correlation.to_numpy())
    distance = curve.distance_mean_mm.to_numpy()[valid]
    observed = curve.pearson_correlation.to_numpy()[valid]
    weight = np.sqrt(curve.pair_count.to_numpy()[valid])
    if model == "constant":
        estimate = np.asarray([np.average(observed, weights=weight)])
        lower, upper = np.asarray([-0.95]), np.asarray([0.95])
    else:
        offset = float(observed[-1])
        amplitude = float(max(observed[0] - offset, 1e-3))
        estimate = np.asarray([offset, amplitude, 2.0])
        lower = np.asarray([-0.95, 0.0, 0.05])
        upper = np.asarray([0.95, 1.5, 50.0])
        if model == "stretched":
            estimate = np.r_[estimate, 1.0]
            lower = np.r_[lower, 0.25]
            upper = np.r_[upper, 4.0]

    result = least_squares(
        lambda theta: weight * (curve_value(model, distance, theta) - observed),
        estimate,
        bounds=(lower, upper),
        max_nfev=10_000,
    )
    prediction = curve_value(model, distance, result.x)
    rmse = float(np.sqrt(np.average(np.square(prediction - observed), weights=weight)))
    output = {
        "model": model,
        "offset": float(result.x[0]),
        "amplitude": float(result.x[1]) if model != "constant" else 0.0,
        "correlation_length_mm": float(result.x[2]) if model != "constant" else np.nan,
        "alpha": (
            float(result.x[3])
            if model == "stretched"
            else (2.0 if model == "gaussian" else (1.0 if model == "exponential" else np.nan))
        ),
        "weighted_rmse": rmse,
        "optimizer_success": bool(result.success),
    }
    return output


def grouped_folds(dataset_ids: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    unique = np.unique(dataset_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    return [part for part in np.array_split(unique, folds) if len(part)]


def resample_recordings(
    rng: np.random.Generator, indices: np.ndarray, dataset_ids: np.ndarray
) -> np.ndarray:
    groups = np.unique(dataset_ids[indices])
    sampled = rng.choice(groups, size=len(groups), replace=True)
    return np.concatenate([indices[dataset_ids[indices] == group] for group in sampled])


def all_window_curves(
    observations: np.ndarray,
    time_ms: np.ndarray,
    indices: np.ndarray,
) -> dict[str, pd.DataFrame]:
    return {
        name: distance_binned_correlation(observations[indices], time_ms, start, end)
        for name, (start, end) in WINDOWS_MS.items()
    }


def bootstrap_curves_and_parameters(
    observations: np.ndarray,
    time_ms: np.ndarray,
    indices: np.ndarray,
    dataset_ids: np.ndarray,
    selected_model: str,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    curve_rows, parameter_rows = [], []
    for replicate in range(replicates):
        sampled = resample_recordings(rng, indices, dataset_ids)
        for window, (start, end) in WINDOWS_MS.items():
            curve = distance_binned_correlation(
                observations[sampled], time_ms, start, end
            )
            curve["bootstrap"] = replicate
            curve["window"] = window
            curve_rows.append(curve)
            fit = fit_curve(selected_model, curve)
            parameter_rows.append({"bootstrap": replicate, "window": window, **fit})
    return pd.concat(curve_rows, ignore_index=True), pd.DataFrame(parameter_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_general_spatial_v5.json")
    parser.add_argument("--output", default="distance_correlation_analysis")
    parser.add_argument("--simulated-events", type=int, default=1024)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    archive = np.load(args.real)
    observations = archive["observations"][:, :, : len(COORDS)]
    time_ms = archive["time_ms"]
    metadata = pd.read_csv(args.metadata)
    dataset_ids = metadata.dataset.to_numpy()
    split_indices = {
        split: np.flatnonzero(metadata.split.eq(split).to_numpy())
        for split in ("calibration", "validation", "test")
    }

    # Select the distance law using calibration recordings only.
    cv_rows = []
    calibration = split_indices["calibration"]
    calibration_ids = dataset_ids[calibration]
    for fold, heldout_groups in enumerate(
        grouped_folds(calibration_ids, 5, args.seed)
    ):
        heldout = calibration[np.isin(calibration_ids, heldout_groups)]
        training = calibration[~np.isin(calibration_ids, heldout_groups)]
        train_curves = all_window_curves(observations, time_ms, training)
        heldout_curves = all_window_curves(observations, time_ms, heldout)
        for model in MODEL_COMPLEXITY:
            for window in POST_WINDOWS:
                fitted = fit_curve(model, train_curves[window])
                heldout_curve = heldout_curves[window]
                prediction = curve_value(
                    model,
                    heldout_curve.distance_mean_mm.to_numpy(),
                    np.asarray(
                        [
                            fitted["offset"],
                            fitted["amplitude"],
                            fitted["correlation_length_mm"],
                            fitted["alpha"],
                        ]
                    ),
                )
                observed = heldout_curve.pearson_correlation.to_numpy()
                weights = np.sqrt(heldout_curve.pair_count.to_numpy())
                rmse = float(
                    np.sqrt(np.average(np.square(prediction - observed), weights=weights))
                )
                cv_rows.append(
                    {
                        "fold": fold,
                        "heldout_recordings": ";".join(map(str, heldout_groups)),
                        "heldout_events": len(heldout),
                        "window": window,
                        "model": model,
                        "complexity": MODEL_COMPLEXITY[model],
                        "heldout_rmse": rmse,
                    }
                )
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(output / "calibration_group_cv.csv", index=False)
    fold_scores = (
        cv.groupby(["fold", "model", "complexity"], as_index=False)
        .heldout_rmse.mean()
    )
    summary = (
        fold_scores.groupby(["model", "complexity"])
        .agg(
            mean_heldout_rmse=("heldout_rmse", "mean"),
            rmse_se=("heldout_rmse", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        )
        .reset_index()
    )
    best = summary.loc[summary.mean_heldout_rmse.idxmin()]
    threshold = float(best.mean_heldout_rmse + best.rmse_se)
    selected_model = str(
        summary[summary.mean_heldout_rmse <= threshold]
        .sort_values(["complexity", "mean_heldout_rmse", "model"])
        .iloc[0]
        .model
    )
    summary["selected_by_one_se_rule"] = summary.model.eq(selected_model)
    summary.to_csv(output / "model_selection_summary.csv", index=False)

    # Point estimates and descriptive fits. Validation/test never select the law.
    curve_rows, fit_rows = [], []
    point_curves: dict[str, dict[str, pd.DataFrame]] = {}
    for split, indices in split_indices.items():
        point_curves[split] = all_window_curves(observations, time_ms, indices)
        for window, curve in point_curves[split].items():
            curve = curve.copy()
            curve["split"] = split
            curve["window"] = window
            curve_rows.append(curve)
            for model in MODEL_COMPLEXITY:
                fit_rows.append({"split": split, "window": window, **fit_curve(model, curve)})
    correlation_table = pd.concat(curve_rows, ignore_index=True)

    bootstrap_curve_rows, bootstrap_parameter_rows = [], []
    for split, indices in split_indices.items():
        boot_curves, boot_parameters = bootstrap_curves_and_parameters(
            observations,
            time_ms,
            indices,
            dataset_ids,
            selected_model,
            args.bootstrap,
            args.seed + 10_000 * (1 + list(split_indices).index(split)),
        )
        boot_curves["split"] = split
        boot_parameters["split"] = split
        bootstrap_curve_rows.append(boot_curves)
        bootstrap_parameter_rows.append(boot_parameters)
    bootstrap_curves = pd.concat(bootstrap_curve_rows, ignore_index=True)
    bootstrap_parameters = pd.concat(bootstrap_parameter_rows, ignore_index=True)

    ci = (
        bootstrap_curves.groupby(["split", "window", "distance_bin"])
        .pearson_correlation.quantile([0.025, 0.975])
        .unstack()
        .rename(columns={0.025: "correlation_ci_low", 0.975: "correlation_ci_high"})
        .reset_index()
    )
    correlation_table = correlation_table.merge(
        ci, on=["split", "window", "distance_bin"], how="left"
    )
    correlation_table.to_csv(output / "correlation_by_distance.csv", index=False)
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(output / "descriptive_model_fits.csv", index=False)
    bootstrap_parameters.to_csv(output / "bootstrap_parameters.csv", index=False)

    # Calibration-frozen prediction on held-out splits.
    heldout_rows = []
    for window in WINDOWS_MS:
        calibration_fit = fit_curve(selected_model, point_curves["calibration"][window])
        theta = np.asarray(
            [
                calibration_fit["offset"],
                calibration_fit["amplitude"],
                calibration_fit["correlation_length_mm"],
                calibration_fit["alpha"],
            ]
        )
        for split in ("validation", "test"):
            curve = point_curves[split][window]
            prediction = curve_value(selected_model, curve.distance_mean_mm.to_numpy(), theta)
            observed = curve.pearson_correlation.to_numpy()
            weights = np.sqrt(curve.pair_count.to_numpy())
            heldout_rows.append(
                {
                    "fit_split": "calibration",
                    "evaluation_split": split,
                    "window": window,
                    "model": selected_model,
                    "weighted_rmse": float(
                        np.sqrt(np.average(np.square(prediction - observed), weights=weights))
                    ),
                    **{f"calibration_{key}": value for key, value in calibration_fit.items() if key != "model"},
                }
            )
    heldout = pd.DataFrame(heldout_rows)
    heldout.to_csv(output / "heldout_prediction.csv", index=False)

    # Apply exactly the same estimator to v5 simulated 0/1 errors.
    config = load_config(Path(args.config), Path(args.profile))
    config["n_events"] = args.simulated_events
    config["seed"] = args.seed + 500_000
    config["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
    config["output"]["save_probabilities"] = False
    simulated, _, simulated_time, parameters, _ = simulate(config)
    simulation_curves = all_window_curves(
        simulated, simulated_time, np.arange(len(simulated))
    )
    simulation_rows = []
    for window, curve in simulation_curves.items():
        curve = curve.copy()
        curve["split"] = "v5_simulation"
        curve["window"] = window
        simulation_rows.append(curve)
        fit_rows.append(
            {"split": "v5_simulation", "window": window, **fit_curve(selected_model, curve)}
        )
    pd.concat(simulation_rows, ignore_index=True).to_csv(
        output / "simulation_correlation_by_distance.csv", index=False
    )
    pd.DataFrame(fit_rows).to_csv(output / "descriptive_model_fits.csv", index=False)
    simulation_comparison_rows = []
    for split, curves in point_curves.items():
        for window, real_curve in curves.items():
            simulated_curve = simulation_curves[window]
            weights = np.sqrt(real_curve.pair_count.to_numpy())
            simulation_comparison_rows.append(
                {
                    "real_split": split,
                    "window": window,
                    "weighted_rmse": float(
                        np.sqrt(
                            np.average(
                                np.square(
                                    real_curve.pearson_correlation.to_numpy()
                                    - simulated_curve.pearson_correlation.to_numpy()
                                ),
                                weights=weights,
                            )
                        )
                    ),
                }
            )
    simulation_comparison = pd.DataFrame(simulation_comparison_rows)
    simulation_comparison.to_csv(output / "simulation_vs_real_rmse.csv", index=False)

    # Figure.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    colors = {
        "baseline_-20_-3": "0.45",
        "onset_0_0.5": "tab:red",
        "early_0.5_1.5": "tab:orange",
        "mid_1.5_3": "tab:green",
        "late_5_10": "tab:blue",
    }
    for window, color in colors.items():
        curve = correlation_table[
            correlation_table.split.eq("calibration") & correlation_table.window.eq(window)
        ]
        axes[0, 0].plot(
            curve.distance_mean_mm,
            curve.pearson_correlation,
            marker="o",
            color=color,
            label=window,
        )
        axes[0, 0].fill_between(
            curve.distance_mean_mm,
            curve.correlation_ci_low,
            curve.correlation_ci_high,
            color=color,
            alpha=0.10,
        )
    axes[0, 0].set(
        title="MAIN calibration: two-qubit correlation",
        xlabel="qubit-pair distance (mm)",
        ylabel="Pearson correlation",
    )
    axes[0, 0].legend(frameon=False, fontsize=8)

    order = summary.sort_values("mean_heldout_rmse")
    axes[0, 1].errorbar(
        order.mean_heldout_rmse,
        np.arange(len(order)),
        xerr=order.rmse_se,
        fmt="o",
    )
    axes[0, 1].set_yticks(np.arange(len(order)), order.model)
    axes[0, 1].axvline(threshold, color="tab:red", linestyle="--")
    axes[0, 1].set(
        title="Calibration-only model selection",
        xlabel="recording-group CV RMSE",
    )

    comparison_window = "post_0_10"
    for split, label, color in (
        ("calibration", "MAIN calibration", "tab:blue"),
        ("validation", "MAIN validation", "tab:orange"),
        ("test", "MAIN test", "tab:green"),
    ):
        curve = correlation_table[
            correlation_table.split.eq(split) & correlation_table.window.eq(comparison_window)
        ]
        axes[1, 0].plot(
            curve.distance_mean_mm,
            curve.pearson_correlation,
            marker="o",
            label=label,
            color=color,
        )
    simulated_curve = simulation_curves[comparison_window]
    axes[1, 0].plot(
        simulated_curve.distance_mean_mm,
        simulated_curve.pearson_correlation,
        marker="s",
        linestyle="--",
        color="black",
        label="v5 simulation",
    )
    axes[1, 0].set(
        title="Real versus simulation (0–10 ms)",
        xlabel="qubit-pair distance (mm)",
        ylabel="Pearson correlation",
    )
    axes[1, 0].legend(frameon=False, fontsize=8)

    selected_fits = fits[
        (fits.split == "calibration")
        & (fits.model == selected_model)
        & ~fits.window.str.startswith("baseline")
    ]
    midpoint = np.asarray(
        [np.mean(WINDOWS_MS[window]) for window in selected_fits.window]
    )
    if selected_model != "constant":
        axes[1, 1].plot(
            midpoint,
            selected_fits.correlation_length_mm,
            marker="o",
            label="correlation length",
        )
        axes[1, 1].set_ylabel("correlation length (mm)")
    else:
        axes[1, 1].plot(midpoint, selected_fits.offset, marker="o", label="constant correlation")
        axes[1, 1].set_ylabel("constant correlation")
    axes[1, 1].axvline(0, color="0.5", linestyle=":")
    axes[1, 1].set(title=f"Selected law: {selected_model}", xlabel="window midpoint (ms)")
    axes[1, 1].legend(frameon=False)
    fig.savefig(output / "distance_correlation_analysis.png", dpi=180)
    plt.close(fig)

    parameter_ci = (
        bootstrap_parameters.groupby(["split", "window"])[
            ["offset", "amplitude", "correlation_length_mm", "alpha"]
        ]
        .quantile([0.025, 0.5, 0.975])
        .reset_index()
    )
    parameter_ci.to_csv(output / "parameter_confidence_intervals.csv", index=False)

    report = {
        "estimand": "synchronous connected Pearson correlation of binary qubit errors",
        "formula": "rho_ij = (E[Xi Xj] - E[Xi]E[Xj]) / sqrt(pi(1-pi) pj(1-pj))",
        "distance_summary": "rho(d) is the mean rho_ij for pairs in each distance bin",
        "selected_model": selected_model,
        "selection_rule": "lowest-complexity model within one SE of minimum calibration recording-group CV RMSE",
        "calibration_events": int(len(calibration)),
        "calibration_recordings": int(np.unique(calibration_ids).size),
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_unit": "source recording",
        "validation_or_test_used_for_model_selection": False,
        "test_is_new_blind_test": False,
        "simulated_events": args.simulated_events,
        "simulation_vs_real_rmse": simulation_comparison.to_dict(orient="records"),
        "important_limits": [
            "The correlation includes common event-strength and temporal-envelope effects; fitted offsets represent long-range common-mode correlation.",
            "Rows within a recording are not treated as independent for confidence intervals.",
            "MAIN 100-us sampling cannot resolve microsecond wavefront correlations.",
            "The simulator latent Gaussian-field covariance is not identical to the final binary-error correlation measured here.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("\nSelected model:", selected_model)
    print("\nHeld-out prediction:\n", heldout.to_string(index=False))
    print("\nCalibration selected-model fits:\n", selected_fits.to_string(index=False))


if __name__ == "__main__":
    main()
