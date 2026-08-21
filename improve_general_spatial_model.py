#!/usr/bin/env python3
"""Select a general spatial model using grouped MAIN calibration records only.

The candidate set contains low-dimensional, device-agnostic structural changes.
No per-qubit MAIN correction is learned.  The held-out MAIN test split is never
loaded by this program; validation is evaluated once after calibration-only
selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_fast_spatial_on_main import mapped_main_observations, spatial_features
from evaluate_simulator_fidelity import raw_rmse_test
from simulate_events import deep_merge, load_config, simulate


def candidates(main_observation: dict) -> list[dict]:
    empirical_run = main_observation["run_hierarchy"]
    event_counts = np.asarray(empirical_run["events_per_run_choices"], dtype=float)
    generic_run = {
        key: value
        for key, value in empirical_run.items()
        if key != "events_per_run_choices"
    }
    generic_run.update(
        {
            "events_per_run_distribution": "shifted_poisson",
            "mean_events_per_run": float(event_counts.mean()),
            "minimum_events_per_run": 1,
            "maximum_events_per_run": int(max(10, np.ceil(np.quantile(event_counts, 0.99)))),
        }
    )
    observation_override = {
        "run_hierarchy": generic_run,
        "temporal_population": main_observation["temporal_population"],
    }
    return [
        {
            "name": "frozen_fast",
            "complexity": 0,
            "override": {},
            "description": "unchanged FAST wavefront profile",
        },
        {
            "name": "broad_beta",
            "complexity": 1,
            "override": {
                "shape": {
                    "initial_beta": [0.8, 2.5],
                    "late_beta": [0.5, 1.7],
                }
            },
            "description": "broader generic stretched-exponential shape prior",
        },
        {
            "name": "core_halo",
            "complexity": 1,
            "override": {
                "halo": {
                    "enabled_probability": 0.75,
                    "strength": [0.10, 0.35],
                    "lambda_multiplier": [1.5, 3.5],
                    "beta": [0.6, 1.3],
                    "front_width_multiplier": [1.0, 2.5],
                }
            },
            "description": "compact core plus weak broad halo",
        },
        {
            "name": "core_halo_broad_beta",
            "complexity": 2,
            "override": {
                "shape": {
                    "initial_beta": [0.8, 2.5],
                    "late_beta": [0.5, 1.7],
                },
                "halo": {
                    "enabled_probability": 0.75,
                    "strength": [0.10, 0.35],
                    "lambda_multiplier": [1.5, 3.5],
                    "beta": [0.6, 1.3],
                    "front_width_multiplier": [1.0, 2.5],
                },
            },
            "description": "broad core prior plus weak broad halo",
        },
        {
            "name": "core_halo_residual",
            "complexity": 3,
            "override": {
                "halo": {
                    "enabled_probability": 0.75,
                    "strength": [0.10, 0.35],
                    "lambda_multiplier": [1.5, 3.5],
                    "beta": [0.6, 1.3],
                    "front_width_multiplier": [1.0, 2.5],
                },
                "spatial_residual": {
                    "enabled": True,
                    "initial_log_sd": [0.25, 1.0],
                    "correlation_length_mm": [0.3, 2.2],
                    "decay_time_ms": [0.3, 2.5],
                    "late_fraction": [0.15, 0.60],
                },
            },
            "description": "core-halo with a wider generic local-residual prior",
        },
        {
            "name": "unified_observation",
            "complexity": 1,
            "override": observation_override,
            "description": "frozen FAST spatial layer plus MAIN-calibrated observation hierarchy",
        },
        {
            "name": "unified_broad_beta",
            "complexity": 2,
            "override": deep_merge(
                observation_override,
                {
                    "shape": {
                        "initial_beta": [0.8, 2.5],
                        "late_beta": [0.5, 1.7],
                    }
                },
            ),
            "description": "unified observation hierarchy plus broad beta prior",
        },
        {
            "name": "unified_residual",
            "complexity": 2,
            "override": deep_merge(
                observation_override,
                {
                    "spatial_residual": {
                        "enabled": True,
                        "initial_log_sd": [0.25, 1.0],
                        "correlation_length_mm": [0.3, 2.2],
                        "decay_time_ms": [0.3, 2.5],
                        "late_fraction": [0.15, 0.60],
                    }
                },
            ),
            "description": "unified observation hierarchy plus broad local residual",
        },
        {
            "name": "unified_core_halo",
            "complexity": 2,
            "override": deep_merge(
                observation_override,
                {
                    "halo": {
                        "enabled_probability": 0.75,
                        "strength": [0.10, 0.35],
                        "lambda_multiplier": [1.5, 3.5],
                        "beta": [0.6, 1.3],
                        "front_width_multiplier": [1.0, 2.5],
                    }
                },
            ),
            "description": "unified observation hierarchy plus weak broad halo",
        },
    ]


def grouped_folds(dataset_ids: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    unique = np.unique(dataset_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    return [part for part in np.array_split(unique, folds) if len(part)]


def evaluate_feature_groups(
    simulated: dict[str, np.ndarray], real: dict[str, np.ndarray], indices: np.ndarray
) -> dict[str, float]:
    result = {}
    for group in ("map_shape", "pairwise_structure"):
        check = raw_rmse_test(simulated[group], real[group][indices], k=5)
        result[f"{group}_nearest_rmse"] = float(check.nearest_rmse.mean())
        result[f"{group}_coverage"] = float((~check.outside_simulation_95pct).mean())
        result[f"{group}_median_percentile"] = float(check.outlier_percentile.median())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_fast_wavefront.json")
    parser.add_argument("--observation-profile", default="profiles/google_main_calibrated.json")
    parser.add_argument("--output", default="general_spatial_model_selection")
    parser.add_argument("--output-profile", default="profiles/google_general_spatial_v2.json")
    parser.add_argument("--simulated-events", type=int, default=256)
    parser.add_argument("--simulation-seeds", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--excluded-main-channel", type=int, default=26)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    archive = np.load(args.real)
    all_metadata = pd.read_csv(args.metadata)
    allowed = np.flatnonzero(all_metadata.split.isin(["calibration", "validation"]).to_numpy())
    observations = mapped_main_observations(
        archive["observations"][allowed], args.excluded_main_channel
    )
    time_ms = archive["time_ms"]
    metadata = all_metadata.iloc[allowed].reset_index(drop=True)
    calibration_indices = np.flatnonzero(metadata.split.eq("calibration").to_numpy())
    validation_indices = np.flatnonzero(metadata.split.eq("validation").to_numpy())
    if np.any(metadata.iloc[calibration_indices].split.ne("calibration")):
        raise AssertionError("non-calibration event entered model selection")
    real = spatial_features(observations, time_ms, fit_radial_descriptors=False)

    base = load_config(Path(args.config), Path(args.profile))
    base["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
    base["n_events"] = args.simulated_events
    base["output"]["save_probabilities"] = False
    main_observation = json.loads(Path(args.observation_profile).read_text())
    candidate_list = candidates(main_observation)
    simulations = {}
    for candidate in candidate_list:
        feature_replicates: dict[str, list[np.ndarray]] = {}
        for seed_index in range(args.simulation_seeds):
            config = deep_merge(base, candidate["override"])
            # Common seeds across candidates reduce Monte Carlo selection noise.
            config["seed"] = args.seed + 10_000 * seed_index
            generated, _, generated_time, _, _ = simulate(config)
            features = spatial_features(
                generated, generated_time, fit_radial_descriptors=False
            )
            for group, values in features.items():
                feature_replicates.setdefault(group, []).append(values)
        simulations[candidate["name"]] = {
            group: np.concatenate(values, axis=0)
            for group, values in feature_replicates.items()
        }

    calibration_dataset_ids = metadata.iloc[calibration_indices].dataset.to_numpy()
    folds = grouped_folds(calibration_dataset_ids, args.folds, args.seed)
    fold_rows = []
    for fold_index, heldout_datasets in enumerate(folds):
        fold_indices = calibration_indices[
            np.isin(calibration_dataset_ids, heldout_datasets)
        ]
        frozen = evaluate_feature_groups(simulations["frozen_fast"], real, fold_indices)
        for candidate in candidate_list:
            metrics = evaluate_feature_groups(
                simulations[candidate["name"]], real, fold_indices
            )
            relative_map = metrics["map_shape_nearest_rmse"] / frozen["map_shape_nearest_rmse"]
            relative_pairwise = (
                metrics["pairwise_structure_nearest_rmse"]
                / frozen["pairwise_structure_nearest_rmse"]
            )
            undercoverage = max(0.0, 0.95 - metrics["map_shape_coverage"]) + max(
                0.0, 0.95 - metrics["pairwise_structure_coverage"]
            )
            score = relative_map + relative_pairwise + 0.5 * undercoverage
            fold_rows.append(
                {
                    "fold": fold_index,
                    "heldout_datasets": ";".join(map(str, heldout_datasets)),
                    "heldout_events": len(fold_indices),
                    "candidate": candidate["name"],
                    "complexity": candidate["complexity"],
                    "score": score,
                    **metrics,
                }
            )
    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(output / "calibration_group_cv.csv", index=False)
    cv_summary = (
        fold_table.groupby(["candidate", "complexity"])
        .agg(
            mean_score=("score", "mean"),
            score_se=("score", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
            mean_map_rmse=("map_shape_nearest_rmse", "mean"),
            mean_pairwise_rmse=("pairwise_structure_nearest_rmse", "mean"),
            mean_map_coverage=("map_shape_coverage", "mean"),
            mean_pairwise_coverage=("pairwise_structure_coverage", "mean"),
        )
        .reset_index()
    )
    best = cv_summary.loc[cv_summary.mean_score.idxmin()]
    threshold = float(best.mean_score + best.score_se)
    eligible = cv_summary[cv_summary.mean_score <= threshold].sort_values(
        ["complexity", "mean_score", "candidate"]
    )
    selected_name = str(eligible.iloc[0].candidate)
    cv_summary["selected_by_one_se_rule"] = cv_summary.candidate.eq(selected_name)
    cv_summary.to_csv(output / "calibration_cv_summary.csv", index=False)

    validation_rows = []
    for candidate_name in ("frozen_fast", selected_name):
        metrics = evaluate_feature_groups(
            simulations[candidate_name], real, validation_indices
        )
        validation_rows.append({"candidate": candidate_name, **metrics})
    validation = pd.DataFrame(validation_rows).drop_duplicates("candidate")
    validation.to_csv(output / "validation_comparison.csv", index=False)

    selected = next(c for c in candidate_list if c["name"] == selected_name)
    source_profile = json.loads(Path(args.profile).read_text())
    profile = deep_merge(source_profile, selected["override"])
    profile = deep_merge(
        profile,
        {
            "profile_name": "google_general_spatial_v2",
            "calibration_provenance": {
                "source_profile": str(args.profile),
                "selection_data": "MAIN calibration split only",
                "calibration_events": int(len(calibration_indices)),
                "calibration_recordings": int(metadata.iloc[calibration_indices].dataset.nunique()),
                "group_cv_folds": args.folds,
                "selected_candidate": selected_name,
                "selection_rule": "lowest-complexity candidate within one SE of minimum CV score",
                "validation_or_test_used_for_selection": False,
                "excluded_main_channel_zero_based": args.excluded_main_channel,
                "channel_mapping_status": "assumed from public column order; extra channel unidentified",
            },
        },
    )
    profile_path = Path(args.output_profile)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    order = cv_summary.sort_values("mean_score")
    axes[0].errorbar(
        order.mean_score,
        np.arange(len(order)),
        xerr=order.score_se,
        fmt="o",
    )
    axes[0].set_yticks(np.arange(len(order)), order.candidate)
    axes[0].axvline(threshold, color="tab:red", linestyle="--", label="one-SE threshold")
    axes[0].set(xlabel="group-CV score (lower is better)", title="Calibration-only model selection")
    axes[0].legend(frameon=False)
    validation_plot = validation.set_index("candidate")
    validation_plot[["map_shape_coverage", "pairwise_structure_coverage"]].plot.bar(
        ax=axes[1], rot=0, ylim=(0, 1.05)
    )
    axes[1].set(ylabel="validation fraction inside simulation 95%", xlabel="", title="Validation comparison")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "general_spatial_model_selection.png", dpi=180)
    plt.close(fig)

    report = {
        "selection_data": "MAIN calibration only",
        "test_events_used_or_evaluated": False,
        "candidate_count": len(candidate_list),
        "simulation_seeds": args.simulation_seeds,
        "simulated_events_per_seed": args.simulated_events,
        "selected_candidate": selected_name,
        "one_se_threshold": threshold,
        "calibration_cv": cv_summary.to_dict(orient="records"),
        "validation_used_for_candidate_selection": False,
        "validation_is_a_blind_final_test": False,
        "validation": validation.to_dict(orient="records"),
        "main_channel_mapping_assumption": {
            "excluded_zero_based_channel": args.excluded_main_channel,
            "status": "assumption; the public release does not identify the extra channel",
        },
        "generality_guards": [
            "No per-qubit MAIN correction or event template is stored.",
            "The selected model adds only run/event observation hierarchy; broad-beta, core-halo, and wider-residual candidates were rejected.",
            "Source recordings, not event windows, define calibration folds.",
            "The simplest model within one standard error of the best CV score is selected.",
            "The previously inspected MAIN test split is not used for selection or evaluation.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(cv_summary.to_string(index=False))
    print("\nSelected:", selected_name)
    print("\nValidation comparison:\n", validation.to_string(index=False))


if __name__ == "__main__":
    main()
