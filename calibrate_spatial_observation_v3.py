#!/usr/bin/env python3
"""Calibrate a low-dimensional Google spatial observation layer.

Only MAIN calibration recordings are used for model selection and coefficient
estimation.  The already-inspected validation split is evaluated once for an
honest development check; the MAIN test split is not evaluated here.

The latent FAST wavefront model remains frozen.  Candidates add at most:
  * chip-wide common-mode spatial mixing, and
  * a five-coefficient smooth quadratic device response.

There is no event template, epicenter list, or free per-qubit correction.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from analyze_fast import COORDS
from evaluate_fast_spatial_on_main import mapped_main_observations, spatial_features
from evaluate_simulator_fidelity import raw_rmse_test
from simulate_events import deep_merge, load_config, quadratic_coordinate_field, simulate


def candidate_definitions() -> list[dict]:
    return [
        {
            "name": "v2_frozen",
            "complexity": 0,
            "fit_smooth_device_response": False,
            "override": {},
        },
        {
            "name": "smooth_device",
            "complexity": 1,
            "fit_smooth_device_response": True,
            "override": {},
        },
        {
            "name": "common_mode_low_smooth_device",
            "complexity": 2,
            "fit_smooth_device_response": True,
            "override": {
                "observation_spatial_mixing": {
                    "enabled": True,
                    "global_fraction": [0.10, 0.35],
                }
            },
        },
        {
            "name": "common_mode_mid_smooth_device",
            "complexity": 2,
            "fit_smooth_device_response": True,
            "override": {
                "observation_spatial_mixing": {
                    "enabled": True,
                    "global_fraction": [0.25, 0.55],
                }
            },
        },
        {
            "name": "common_mode_high_smooth_device",
            "complexity": 2,
            "fit_smooth_device_response": True,
            "override": {
                "observation_spatial_mixing": {
                    "enabled": True,
                    "global_fraction": [0.40, 0.70],
                }
            },
        },
    ]


def grouped_folds(dataset_ids: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    unique = np.unique(dataset_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    return [part for part in np.array_split(unique, folds) if len(part)]


def smooth_coefficients(
    real_maps: np.ndarray,
    simulated_maps: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Fit five smooth coefficients to aggregate normalized spatial maps."""
    real_mean = real_maps.reshape(-1, 5, len(COORDS)).mean(axis=(0, 1))
    simulation_mean = simulated_maps.reshape(-1, 5, len(COORDS)).mean(axis=(0, 1))
    target = np.log((real_mean + 1e-5) / (simulation_mean + 1e-5))
    centered = COORDS - COORDS.mean(axis=0)
    x, y = (centered / COORDS.std(axis=0)).T
    basis = np.column_stack((x, y, x * x - 1.0, y * y - 1.0, x * y))
    return np.linalg.solve(
        basis.T @ basis + ridge * np.eye(basis.shape[1]), basis.T @ target
    )


def simulate_features(config: dict, seeds: list[int], events: int) -> dict[str, np.ndarray]:
    collected: dict[str, list[np.ndarray]] = {}
    for seed in seeds:
        replicate = copy.deepcopy(config)
        replicate["seed"] = seed
        replicate["n_events"] = events
        observations, _, time_ms, _, _ = simulate(replicate)
        features = spatial_features(observations, time_ms, fit_radial_descriptors=False)
        for name, values in features.items():
            collected.setdefault(name, []).append(values)
    return {name: np.concatenate(values, axis=0) for name, values in collected.items()}


def population_mean_temporal_curve(
    config: dict, seeds: list[int], events: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a population mean without retaining every simulated event."""
    accumulated = None
    total_events = 0
    result_time = None
    for seed in seeds:
        replicate = copy.deepcopy(config)
        replicate["seed"] = seed
        replicate["n_events"] = events
        observations, _, time_ms, _, _ = simulate(replicate)
        curve_sum = observations.sum(axis=(0, 2), dtype=np.float64) / observations.shape[2]
        accumulated = curve_sum if accumulated is None else accumulated + curve_sum
        total_events += len(observations)
        result_time = time_ms
    assert accumulated is not None and result_time is not None
    return result_time, accumulated / total_events


def energy_distance_multivariate(x: np.ndarray, y: np.ndarray, scale: np.ndarray) -> float:
    """Biased non-negative multivariate energy distance after fixed scaling."""
    x_scaled = x / scale
    y_scaled = y / scale
    value = (
        2 * cdist(x_scaled, y_scaled).mean()
        - cdist(x_scaled, x_scaled).mean()
        - cdist(y_scaled, y_scaled).mean()
    )
    return float(max(value, 0.0))


def metrics(
    simulated: dict[str, np.ndarray],
    real: dict[str, np.ndarray],
    indices: np.ndarray,
    scale_indices: np.ndarray,
) -> dict[str, float]:
    real_maps = real["map_shape"][indices]
    map_scale = real["map_shape"][scale_indices].std(axis=0, ddof=1)
    map_scale = np.maximum(map_scale, np.quantile(map_scale[map_scale > 0], 0.10))
    pair_scale = real["pairwise_structure"][scale_indices].std(axis=0, ddof=1)
    pair_scale = np.maximum(pair_scale, np.quantile(pair_scale[pair_scale > 0], 0.10))
    radius_w1 = np.mean(
        [
            wasserstein_distance(
                simulated["effective_radius_mm"][:, window],
                real["effective_radius_mm"][indices, window],
            )
            for window in range(5)
        ]
    )
    anisotropy_w1 = np.mean(
        [
            wasserstein_distance(
                simulated["anisotropy"][:, window],
                real["anisotropy"][indices, window],
            )
            for window in range(5)
        ]
    )
    return {
        "map_energy": energy_distance_multivariate(
            simulated["map_shape"], real_maps, map_scale
        ),
        "pairwise_energy": energy_distance_multivariate(
            simulated["pairwise_structure"],
            real["pairwise_structure"][indices],
            pair_scale,
        ),
        "mean_map_rmse": float(
            np.sqrt(np.mean(np.square(simulated["map_shape"].mean(0) - real_maps.mean(0))))
        ),
        "radius_w1_mm": float(radius_w1),
        "anisotropy_w1": float(anisotropy_w1),
    }


def add_device_response(config: dict, coefficients: np.ndarray) -> dict:
    return deep_merge(
        config,
        {
            "device_spatial_response": {
                "enabled": True,
                "model": "quadratic_log_field",
                "coefficients": [float(value) for value in coefficients],
                "maximum_abs_log_sensitivity": 0.75,
            }
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_general_spatial_v2.json")
    parser.add_argument("--output", default="spatial_observation_v3")
    parser.add_argument("--output-profile", default="profiles/google_general_spatial_v3.json")
    parser.add_argument("--events-per-seed", type=int, default=384)
    parser.add_argument("--simulation-seeds", type=int, default=2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--excluded-main-channel", type=int, default=26)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    archive = np.load(args.real)
    all_metadata = pd.read_csv(args.metadata)
    allowed = np.flatnonzero(all_metadata.split.isin(["calibration", "validation"]).to_numpy())
    metadata = all_metadata.iloc[allowed].reset_index(drop=True)
    calibration_indices = np.flatnonzero(metadata.split.eq("calibration").to_numpy())
    validation_indices = np.flatnonzero(metadata.split.eq("validation").to_numpy())
    observations = mapped_main_observations(
        archive["observations"][allowed], args.excluded_main_channel
    )
    real = spatial_features(observations, archive["time_ms"], fit_radial_descriptors=False)

    base = load_config(Path(args.config), Path(args.profile))
    base["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
    base["output"]["save_probabilities"] = False
    candidates = candidate_definitions()
    folds = grouped_folds(
        metadata.iloc[calibration_indices].dataset.to_numpy(), args.folds, args.seed
    )
    seeds = [args.seed + 10_000 * index for index in range(args.simulation_seeds)]

    fold_rows = []
    coefficient_rows = []
    for fold_index, heldout_datasets in enumerate(folds):
        heldout = calibration_indices[
            np.isin(
                metadata.iloc[calibration_indices].dataset.to_numpy(), heldout_datasets
            )
        ]
        training = calibration_indices[~np.isin(calibration_indices, heldout)]
        candidate_results = {}
        for candidate in candidates:
            candidate_config = deep_merge(base, candidate["override"])
            uncalibrated = simulate_features(
                candidate_config, seeds, args.events_per_seed
            )
            coefficients = np.zeros(5)
            if candidate["fit_smooth_device_response"]:
                coefficients = smooth_coefficients(
                    real["map_shape"][training],
                    uncalibrated["map_shape"],
                    args.ridge,
                )
                candidate_config = add_device_response(candidate_config, coefficients)
                simulated = simulate_features(
                    candidate_config, seeds, args.events_per_seed
                )
            else:
                simulated = uncalibrated
            candidate_results[candidate["name"]] = metrics(
                simulated, real, heldout, training
            )
            coefficient_rows.append(
                {
                    "fold": fold_index,
                    "candidate": candidate["name"],
                    **{f"coefficient_{i}": value for i, value in enumerate(coefficients)},
                }
            )
        frozen = candidate_results["v2_frozen"]
        for candidate in candidates:
            values = candidate_results[candidate["name"]]
            ratio_metrics = {
                f"relative_{name}": values[name] / max(frozen[name], 1e-12)
                for name in values
            }
            score = float(np.mean(list(ratio_metrics.values())))
            fold_rows.append(
                {
                    "fold": fold_index,
                    "heldout_recordings": ";".join(map(str, heldout_datasets)),
                    "heldout_events": len(heldout),
                    "candidate": candidate["name"],
                    "complexity": candidate["complexity"],
                    "score": score,
                    **values,
                    **ratio_metrics,
                }
            )

    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(output / "calibration_group_cv.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(output / "fold_coefficients.csv", index=False)
    summary = (
        fold_table.groupby(["candidate", "complexity"])
        .agg(
            mean_score=("score", "mean"),
            score_se=("score", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
            mean_map_energy=("map_energy", "mean"),
            mean_pairwise_energy=("pairwise_energy", "mean"),
            mean_map_rmse=("mean_map_rmse", "mean"),
            mean_radius_w1_mm=("radius_w1_mm", "mean"),
            mean_anisotropy_w1=("anisotropy_w1", "mean"),
        )
        .reset_index()
    )
    best = summary.loc[summary.mean_score.idxmin()]
    one_se_threshold = float(best.mean_score + best.score_se)
    eligible = summary[summary.mean_score <= one_se_threshold].sort_values(
        ["complexity", "mean_score", "candidate"]
    )
    selected_name = str(eligible.iloc[0].candidate)
    summary["selected_by_one_se_rule"] = summary.candidate.eq(selected_name)
    summary.to_csv(output / "calibration_cv_summary.csv", index=False)

    selected = next(item for item in candidates if item["name"] == selected_name)
    final_config = deep_merge(base, selected["override"])
    uncalibrated_final = simulate_features(
        final_config, seeds, max(args.events_per_seed, 512)
    )
    final_coefficients = np.zeros(5)
    if selected["fit_smooth_device_response"]:
        final_coefficients = smooth_coefficients(
            real["map_shape"][calibration_indices],
            uncalibrated_final["map_shape"],
            args.ridge,
        )
        final_config = add_device_response(final_config, final_coefficients)

    validation_seeds = [args.seed + 500_000 + 10_000 * i for i in range(3)]
    validation_rows = []
    validation_features = {}
    for name, config in (("v2_frozen", base), (selected_name, final_config)):
        generated = simulate_features(config, validation_seeds, 512)
        validation_features[name] = generated
        values = metrics(
            generated,
            real,
            validation_indices,
            calibration_indices,
        )
        validation_rows.append({"candidate": name, **values})
    validation = pd.DataFrame(validation_rows).drop_duplicates("candidate")
    validation.to_csv(output / "validation_comparison.csv", index=False)

    nearest_rows = []
    for name, generated in validation_features.items():
        for group in ("map_shape", "pairwise_structure"):
            nearest = raw_rmse_test(
                generated[group], real[group][validation_indices], k=5
            )
            nearest_rows.append(
                {
                    "model": name,
                    "feature": group,
                    "nearest_rmse": float(nearest.nearest_rmse.mean()),
                    "coverage_95": float((~nearest.outside_simulation_95pct).mean()),
                    "median_percentile": float(nearest.outlier_percentile.median()),
                }
            )
    pd.DataFrame(nearest_rows).to_csv(
        output / "validation_nearest_metrics.csv", index=False
    )

    temporal_rows = []
    for name, config in (("v2", base), ("v3", final_config)):
        simulated_time, simulated_curve = population_mean_temporal_curve(
            config, validation_seeds, 512
        )
        real_selected = np.isin(np.round(archive["time_ms"], 8), np.round(simulated_time, 8))
        real_curve = observations[validation_indices][:, real_selected].mean(axis=(0, 2))
        if len(real_curve) != len(simulated_curve):
            raise ValueError("real and simulated temporal grids do not match")
        temporal_rows.append(
            {
                "model": name,
                "population_mean_temporal_rmse": float(
                    np.sqrt(np.mean(np.square(simulated_curve - real_curve)))
                ),
            }
        )
    pd.DataFrame(temporal_rows).to_csv(
        output / "validation_temporal_sanity.csv", index=False
    )

    source_profile = json.loads(Path(args.profile).read_text())
    profile_override = selected["override"]
    if selected["fit_smooth_device_response"]:
        profile_override = deep_merge(
            profile_override,
            {"device_spatial_response": final_config["device_spatial_response"]},
        )
    profile = deep_merge(source_profile, profile_override)
    profile["profile_name"] = "google_general_spatial_v3"
    profile["time"] = {"start_ms": -20.0, "end_ms": 100.0, "dt_ms": 0.1}
    profile["spatial_calibration_provenance"] = {
        "selection_data": "MAIN calibration recordings only",
        "calibration_events": int(len(calibration_indices)),
        "calibration_recordings": int(metadata.iloc[calibration_indices].dataset.nunique()),
        "selected_candidate": selected_name,
        "group_cv_folds": args.folds,
        "ridge": args.ridge,
        "validation_or_test_used_for_selection": False,
        "free_per_qubit_parameters": False,
        "smooth_device_coefficients": 5 if selected["fit_smooth_device_response"] else 0,
        "excluded_main_channel_zero_based": args.excluded_main_channel,
        "channel_mapping_status": "assumed from public column order; extra channel unidentified",
    }
    profile_path = Path(args.output_profile)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    ordered = summary.sort_values("mean_score")
    axes[0].errorbar(
        ordered.mean_score,
        np.arange(len(ordered)),
        xerr=ordered.score_se,
        fmt="o",
    )
    axes[0].set_yticks(np.arange(len(ordered)), ordered.candidate)
    axes[0].axvline(one_se_threshold, color="tab:red", linestyle="--")
    axes[0].set(title="Calibration-record CV", xlabel="distribution score (lower is better)")

    validation_plot = validation.assign(
        display_name=validation.candidate.map(
            {"v2_frozen": "v2", selected_name: "v3"}
        ).fillna(validation.candidate)
    ).set_index("display_name")
    validation_plot[["mean_map_rmse", "radius_w1_mm"]].plot.bar(
        ax=axes[1], rot=0
    )
    axes[1].set(title="Validation spatial errors", xlabel="", ylabel="error")

    real_mean = real["map_shape"][validation_indices].reshape(-1, 5, len(COORDS)).mean((0, 1))
    old_mean = validation_features["v2_frozen"]["map_shape"].reshape(-1, 5, len(COORDS)).mean((0, 1))
    new_mean = validation_features[selected_name]["map_shape"].reshape(-1, 5, len(COORDS)).mean((0, 1))
    axes[2].scatter(real_mean, old_mean, label="v2", alpha=0.8)
    axes[2].scatter(real_mean, new_mean, label="v3", alpha=0.8)
    limits = [min(real_mean.min(), old_mean.min(), new_mean.min()), max(real_mean.max(), old_mean.max(), new_mean.max())]
    axes[2].plot(limits, limits, "k--", linewidth=1)
    axes[2].set(
        title="Mean qubit spatial response",
        xlabel="validation real",
        ylabel="simulation",
    )
    axes[2].legend(frameon=False)
    fig.savefig(output / "spatial_observation_v3.png", dpi=180)
    plt.close(fig)

    report = {
        "selected_candidate": selected_name,
        "profile": str(profile_path),
        "test_split_evaluated": False,
        "main_channel_mapping_assumption": {
            "excluded_zero_based_channel": args.excluded_main_channel,
            "status": "assumed from public column order; extra channel unidentified",
        },
        "calibration_cv": summary.to_dict(orient="records"),
        "final_smooth_coefficients": final_coefficients.tolist(),
        "validation": validation.to_dict(orient="records"),
        "interpretation": [
            "Distribution-level energy distance and descriptor distances are primary; nearest-simulation matching is not used for selection.",
            "The FAST latent wavefront, speed, source, lambda, and beta priors remain frozen.",
            "The device field has five smooth coefficients, not one correction per qubit.",
            "Validation is a development check and is not a new blind final test.",
            "Spatial claims are conditional on the explicit MAIN channel-mapping assumption.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("\nSelected:", selected_name)
    print("Final coefficients:", final_coefficients)
    print("\nValidation:\n", validation.to_string(index=False))


if __name__ == "__main__":
    main()
