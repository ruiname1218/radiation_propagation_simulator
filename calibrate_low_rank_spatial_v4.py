#!/usr/bin/env python3
"""Add low-rank MAIN spatial variability with nested recording-group CV.

The learned object is a covariance basis, not an event-map bank.  Every outer
calibration fold is excluded from both basis estimation and inner model
selection before it is evaluated.  MAIN validation is used only once after the
final calibration-only choice; MAIN test is not evaluated.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_fast import COORDS
from calibrate_spatial_observation_v3 import grouped_folds, metrics, simulate_features
from evaluate_fast_spatial_on_main import mapped_main_observations, spatial_features
from evaluate_simulator_fidelity import raw_rmse_test
from simulate_events import deep_merge, load_config


def candidates() -> list[dict]:
    return [
        {"name": "rank0", "rank": 0, "scale": 0.0, "complexity": 0},
        {"name": "rank2_half", "rank": 2, "scale": 0.5, "complexity": 2},
        {"name": "rank2_full", "rank": 2, "scale": 1.0, "complexity": 2},
        {"name": "rank4_half", "rank": 4, "scale": 0.5, "complexity": 4},
        {"name": "rank4_full", "rank": 4, "scale": 1.0, "complexity": 4},
    ]


def log_map_patterns(maps: np.ndarray) -> np.ndarray:
    averaged = maps.reshape(-1, 5, len(COORDS)).mean(axis=1)
    transformed = np.log(averaged + 1e-3)
    return transformed - transformed.mean(axis=1, keepdims=True)


def learn_missing_covariance_modes(
    real_maps: np.ndarray,
    simulated_maps: np.ndarray,
    rank: int,
    scale: float,
) -> dict:
    """Learn positive covariance missing from simulation in centered log-map space."""
    if rank == 0:
        return {"enabled": False}
    real_patterns = log_map_patterns(real_maps)
    simulated_patterns = log_map_patterns(simulated_maps)
    covariance_difference = np.cov(real_patterns, rowvar=False) - np.cov(
        simulated_patterns, rowvar=False
    )
    covariance_difference = (covariance_difference + covariance_difference.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_difference)
    order = np.argsort(eigenvalues)[::-1]
    positive = order[eigenvalues[order] > 1e-8][:rank]
    if len(positive) == 0:
        return {"enabled": False}
    modes = eigenvectors[:, positive].T
    modes -= modes.mean(axis=1, keepdims=True)
    modes /= np.maximum(np.linalg.norm(modes, axis=1, keepdims=True), 1e-12)
    coefficient_sd = scale * np.sqrt(eigenvalues[positive])
    return {
        "enabled": True,
        "method": "positive_real_minus_simulated_log_map_covariance",
        "rank": int(len(positive)),
        "modes": modes.tolist(),
        "coefficient_sd": coefficient_sd.tolist(),
        "maximum_abs_log_sensitivity": 0.75,
    }


def evaluate(
    simulated: dict[str, np.ndarray],
    real: dict[str, np.ndarray],
    evaluation_indices: np.ndarray,
    scale_indices: np.ndarray,
) -> dict[str, float]:
    values = metrics(simulated, real, evaluation_indices, scale_indices)
    for group, short in (("map_shape", "map"), ("pairwise_structure", "pairwise")):
        nearest = raw_rmse_test(
            simulated[group], real[group][evaluation_indices], k=5
        )
        values[f"{short}_nearest_rmse"] = float(nearest.nearest_rmse.mean())
        values[f"{short}_coverage_95"] = float(
            (~nearest.outside_simulation_95pct).mean()
        )
        values[f"{short}_median_percentile"] = float(
            nearest.outlier_percentile.median()
        )
    return values


SCORE_METRICS = [
    "map_energy",
    "pairwise_energy",
    "mean_map_rmse",
    "radius_w1_mm",
    "anisotropy_w1",
    "map_nearest_rmse",
    "pairwise_nearest_rmse",
]


def relative_score(values: dict[str, float], baseline: dict[str, float]) -> float:
    return float(
        np.mean([values[name] / max(baseline[name], 1e-12) for name in SCORE_METRICS])
    )


def candidate_config(
    base: dict,
    candidate: dict,
    real: dict[str, np.ndarray],
    training_indices: np.ndarray,
    base_simulated: dict[str, np.ndarray],
) -> tuple[dict, dict]:
    mode_config = learn_missing_covariance_modes(
        real["map_shape"][training_indices],
        base_simulated["map_shape"],
        candidate["rank"],
        candidate["scale"],
    )
    return deep_merge(base, {"low_rank_spatial_variation": mode_config}), mode_config


def select_with_group_cv(
    base: dict,
    real: dict[str, np.ndarray],
    eligible_indices: np.ndarray,
    dataset_ids: np.ndarray,
    candidate_list: list[dict],
    base_simulated: dict[str, np.ndarray],
    folds: int,
    seed: int,
    simulation_seeds: list[int],
    events_per_seed: int,
) -> tuple[str, pd.DataFrame]:
    rows = []
    for fold_index, heldout_datasets in enumerate(
        grouped_folds(dataset_ids, folds, seed)
    ):
        heldout = eligible_indices[np.isin(dataset_ids, heldout_datasets)]
        training = eligible_indices[~np.isin(dataset_ids, heldout_datasets)]
        baseline_values = evaluate(base_simulated, real, heldout, training)
        for candidate in candidate_list:
            if candidate["rank"] == 0:
                generated = base_simulated
                mode_config = {"enabled": False, "rank": 0}
            else:
                config, mode_config = candidate_config(
                    base, candidate, real, training, base_simulated
                )
                generated = simulate_features(
                    config, simulation_seeds, events_per_seed
                )
            values = evaluate(generated, real, heldout, training)
            rows.append(
                {
                    "fold": fold_index,
                    "heldout_recordings": ";".join(map(str, heldout_datasets)),
                    "heldout_events": len(heldout),
                    "candidate": candidate["name"],
                    "requested_rank": candidate["rank"],
                    "fitted_rank": mode_config.get("rank", 0),
                    "scale": candidate["scale"],
                    "complexity": candidate["complexity"],
                    "score": relative_score(values, baseline_values),
                    **values,
                }
            )
    table = pd.DataFrame(rows)
    summary = (
        table.groupby(["candidate", "complexity"])
        .agg(
            mean_score=("score", "mean"),
            score_se=("score", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        )
        .reset_index()
    )
    best = summary.loc[summary.mean_score.idxmin()]
    threshold = float(best.mean_score + best.score_se)
    selected = str(
        summary[summary.mean_score <= threshold]
        .sort_values(["complexity", "mean_score", "candidate"])
        .iloc[0]
        .candidate
    )
    table["selected"] = table.candidate.eq(selected)
    return selected, table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_general_spatial_v3.json")
    parser.add_argument("--output", default="low_rank_spatial_v4")
    parser.add_argument("--output-profile", default="profiles/google_general_spatial_v4.json")
    parser.add_argument("--events-per-seed", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--excluded-main-channel", type=int, default=26)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    archive = np.load(args.real)
    all_metadata = pd.read_csv(args.metadata)
    allowed = np.flatnonzero(
        all_metadata.split.isin(["calibration", "validation"]).to_numpy()
    )
    metadata = all_metadata.iloc[allowed].reset_index(drop=True)
    observations = mapped_main_observations(
        archive["observations"][allowed], args.excluded_main_channel
    )
    real = spatial_features(
        observations, archive["time_ms"], fit_radial_descriptors=False
    )
    calibration = np.flatnonzero(metadata.split.eq("calibration").to_numpy())
    validation = np.flatnonzero(metadata.split.eq("validation").to_numpy())
    candidate_list = candidates()

    base = load_config(Path(args.config), Path(args.profile))
    base["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
    base["output"]["save_probabilities"] = False
    base_seed = [args.seed + 800_000]
    base_simulated = simulate_features(
        base, base_seed, args.events_per_seed
    )

    # Honest outer audit: candidate choice happens only inside each outer train.
    outer_rows = []
    selection_rows = []
    calibration_dataset_ids = metadata.iloc[calibration].dataset.to_numpy()
    outer_folds = grouped_folds(calibration_dataset_ids, 5, args.seed + 1)
    for outer_fold, outer_heldout_datasets in enumerate(outer_folds):
        outer_test = calibration[np.isin(calibration_dataset_ids, outer_heldout_datasets)]
        outer_train = calibration[~np.isin(calibration_dataset_ids, outer_heldout_datasets)]
        outer_train_ids = metadata.iloc[outer_train].dataset.to_numpy()
        selected, inner_table = select_with_group_cv(
            base,
            real,
            outer_train,
            outer_train_ids,
            candidate_list,
            base_simulated,
            folds=3,
            seed=args.seed + 100 + outer_fold,
            simulation_seeds=[args.seed + 900_000 + outer_fold],
            events_per_seed=args.events_per_seed,
        )
        inner_table["outer_fold"] = outer_fold
        selection_rows.append(inner_table)
        selected_candidate = next(c for c in candidate_list if c["name"] == selected)
        selected_config, mode_config = candidate_config(
            base, selected_candidate, real, outer_train, base_simulated
        )
        generated = (
            base_simulated
            if selected_candidate["rank"] == 0
            else simulate_features(
                selected_config,
                [args.seed + 1_000_000 + outer_fold],
                args.events_per_seed,
            )
        )
        baseline_values = evaluate(base_simulated, real, outer_test, outer_train)
        selected_values = evaluate(generated, real, outer_test, outer_train)
        for model, values in (("v3", baseline_values), ("selected_v4", selected_values)):
            outer_rows.append(
                {
                    "outer_fold": outer_fold,
                    "heldout_recordings": ";".join(map(str, outer_heldout_datasets)),
                    "heldout_events": len(outer_test),
                    "inner_selected_candidate": selected,
                    "fitted_rank": mode_config.get("rank", 0),
                    "model": model,
                    **values,
                }
            )
    outer = pd.DataFrame(outer_rows)
    outer.to_csv(output / "nested_outer_results.csv", index=False)
    pd.concat(selection_rows, ignore_index=True).to_csv(
        output / "nested_inner_selection.csv", index=False
    )

    # Production choice: grouped CV on all calibration, then one final fit.
    final_selected, final_cv = select_with_group_cv(
        base,
        real,
        calibration,
        calibration_dataset_ids,
        candidate_list,
        base_simulated,
        folds=5,
        seed=args.seed + 2,
        simulation_seeds=[args.seed + 1_100_000],
        events_per_seed=args.events_per_seed,
    )
    final_cv.to_csv(output / "final_calibration_cv.csv", index=False)
    final_candidate = next(c for c in candidate_list if c["name"] == final_selected)
    final_config, final_modes = candidate_config(
        base, final_candidate, real, calibration, base_simulated
    )

    validation_seeds = [args.seed + 1_200_000 + 10_000 * index for index in range(3)]
    validation_rows = []
    validation_features = {}
    for name, config in (("v3", base), ("v4", final_config)):
        generated = simulate_features(config, validation_seeds, 512)
        validation_features[name] = generated
        validation_rows.append(
            {
                "model": name,
                **evaluate(generated, real, validation, calibration),
            }
        )
    validation_table = pd.DataFrame(validation_rows)
    validation_table.to_csv(output / "development_validation.csv", index=False)

    source_profile = json.loads(Path(args.profile).read_text())
    profile = deep_merge(
        source_profile, {"low_rank_spatial_variation": final_modes}
    )
    profile["profile_name"] = "google_general_spatial_v4"
    profile["low_rank_calibration_provenance"] = {
        "selection_data": "MAIN calibration recordings only",
        "calibration_events": int(len(calibration)),
        "calibration_recordings": int(metadata.iloc[calibration].dataset.nunique()),
        "selected_candidate": final_selected,
        "nested_outer_folds": 5,
        "inner_folds": 3,
        "test_split_evaluated": False,
        "validation_used_for_selection": False,
        "event_templates_stored": False,
        "excluded_main_channel_zero_based": args.excluded_main_channel,
        "channel_mapping_status": "assumed from public column order; extra channel unidentified",
    }
    profile_path = Path(args.output_profile)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")

    outer_pivot = outer.pivot(index="outer_fold", columns="model", values=SCORE_METRICS)
    paired_ratios = {}
    for metric_name in SCORE_METRICS:
        paired_ratios[metric_name] = float(
            (outer_pivot[metric_name]["selected_v4"] / outer_pivot[metric_name]["v3"]).mean()
        )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    selections = outer.drop_duplicates("outer_fold").inner_selected_candidate.value_counts()
    selections.plot.bar(ax=axes[0], color="tab:blue")
    axes[0].set(title="Nested-CV selections", ylabel="outer folds", xlabel="")
    selected_metrics = ["map_energy", "pairwise_energy", "map_nearest_rmse", "pairwise_nearest_rmse"]
    x = np.arange(len(selected_metrics))
    axes[1].bar(x - 0.18, [1.0] * len(x), width=0.36, label="v3")
    axes[1].bar(x + 0.18, [paired_ratios[m] for m in selected_metrics], width=0.36, label="v4")
    axes[1].set_xticks(x, [m.replace("_nearest_rmse", "\nnearest") for m in selected_metrics], rotation=15)
    axes[1].set(title="Honest outer-CV relative error", ylabel="v3 = 1 (lower is better)")
    axes[1].legend(frameon=False)
    validation_plot = validation_table.set_index("model")
    validation_plot[["map_energy", "pairwise_energy"]].plot.bar(ax=axes[2], rot=0)
    axes[2].set(title="Development validation", ylabel="distance", xlabel="")
    fig.savefig(output / "low_rank_spatial_v4.png", dpi=180)
    plt.close(fig)

    report = {
        "profile": str(profile_path),
        "final_selected_candidate": final_selected,
        "final_fitted_rank": final_modes.get("rank", 0),
        "nested_outer_mean_v4_over_v3": paired_ratios,
        "outer_fold_selected_candidates": outer.drop_duplicates("outer_fold")[
            ["outer_fold", "inner_selected_candidate"]
        ].to_dict(orient="records"),
        "development_validation": validation_table.to_dict(orient="records"),
        "test_split_evaluated": False,
        "main_channel_mapping_assumption": {
            "excluded_zero_based_channel": args.excluded_main_channel,
            "status": "assumed from public column order; extra channel unidentified",
        },
        "validity_guards": [
            "Outer held-out recordings are excluded from basis fitting and inner candidate selection.",
            "No event map, epicenter list, or nearest real template is stored.",
            "Only positive covariance missing from the v3 simulator is modeled.",
            "Validation is not used for selection and is labeled development validation.",
            "The previously inspected MAIN test split is not reused.",
            "Spatial claims are conditional on the explicit MAIN channel-mapping assumption.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Final selected:", final_selected, "fitted rank:", final_modes.get("rank", 0))
    print("\nNested outer v4/v3 ratios (lower is better):")
    print(json.dumps(paired_ratios, indent=2))
    print("\nDevelopment validation:")
    print(validation_table.to_string(index=False))


if __name__ == "__main__":
    main()
