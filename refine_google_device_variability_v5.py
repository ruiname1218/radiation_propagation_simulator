#!/usr/bin/env python3
"""Refine Google device-level spatial variability using calibration records only."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_fast import COORDS
from calibrate_low_rank_spatial_v4 import SCORE_METRICS, evaluate
from calibrate_spatial_observation_v3 import (
    grouped_folds,
    population_mean_temporal_curve,
    simulate_features,
)
from evaluate_fast_spatial_on_main import mapped_main_observations, spatial_features
from simulate_events import load_config


def definitions() -> list[dict]:
    return [
        {"name": "v3_current", "device_sd": 0.22, "event_sd": 0.10, "complexity": 0},
        {"name": "device_sd_0", "device_sd": 0.00, "event_sd": 0.10, "complexity": 1},
        {"name": "device_sd_005", "device_sd": 0.05, "event_sd": 0.10, "complexity": 1},
        {"name": "device_sd_010", "device_sd": 0.10, "event_sd": 0.10, "complexity": 1},
        {"name": "device_sd_015", "device_sd": 0.15, "event_sd": 0.10, "complexity": 1},
        {"name": "device0_event005", "device_sd": 0.00, "event_sd": 0.05, "complexity": 2},
        {"name": "device010_event005", "device_sd": 0.10, "event_sd": 0.05, "complexity": 2},
    ]


def configured(base: dict, candidate: dict) -> dict:
    result = copy.deepcopy(base)
    result["hierarchical_sensitivity"]["device_log_sd"] = candidate["device_sd"]
    result["hierarchical_sensitivity"]["event_log_sd"] = candidate["event_sd"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_general_spatial_v3.json")
    parser.add_argument("--output", default="google_device_variability_v5")
    parser.add_argument("--output-profile", default="profiles/google_general_spatial_v5.json")
    parser.add_argument("--events-per-seed", type=int, default=384)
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

    base = load_config(Path(args.config), Path(args.profile))
    base["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
    base["output"]["save_probabilities"] = False
    candidate_list = definitions()
    seeds = [args.seed + 1_300_000 + 10_000 * i for i in range(2)]
    simulated = {
        candidate["name"]: simulate_features(
            configured(base, candidate), seeds, args.events_per_seed
        )
        for candidate in candidate_list
    }

    rows = []
    dataset_ids = metadata.iloc[calibration].dataset.to_numpy()
    for fold, heldout_datasets in enumerate(
        grouped_folds(dataset_ids, 5, args.seed + 3)
    ):
        heldout = calibration[np.isin(dataset_ids, heldout_datasets)]
        training = calibration[~np.isin(dataset_ids, heldout_datasets)]
        baseline = evaluate(simulated["v3_current"], real, heldout, training)
        for candidate in candidate_list:
            values = evaluate(simulated[candidate["name"]], real, heldout, training)
            score = float(
                np.mean(
                    [
                        values[name] / max(baseline[name], 1e-12)
                        for name in SCORE_METRICS
                    ]
                )
            )
            rows.append(
                {
                    "fold": fold,
                    "heldout_recordings": ";".join(map(str, heldout_datasets)),
                    "heldout_events": len(heldout),
                    **candidate,
                    "score": score,
                    **values,
                }
            )
    folds = pd.DataFrame(rows)
    folds.to_csv(output / "calibration_group_cv.csv", index=False)
    summary = (
        folds.groupby(["name", "complexity", "device_sd", "event_sd"])
        .agg(
            mean_score=("score", "mean"),
            score_se=("score", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
            mean_map_energy=("map_energy", "mean"),
            mean_pairwise_energy=("pairwise_energy", "mean"),
            mean_map_nearest_rmse=("map_nearest_rmse", "mean"),
            mean_pairwise_nearest_rmse=("pairwise_nearest_rmse", "mean"),
        )
        .reset_index()
    )
    best = summary.loc[summary.mean_score.idxmin()]
    threshold = float(best.mean_score + best.score_se)
    selected_name = str(
        summary[summary.mean_score <= threshold]
        .sort_values(["complexity", "mean_score", "name"])
        .iloc[0]
        ["name"]
    )
    summary["selected_by_one_se_rule"] = summary.name.eq(selected_name)
    summary.to_csv(output / "calibration_cv_summary.csv", index=False)
    selected = next(c for c in candidate_list if c["name"] == selected_name)
    final_config = configured(base, selected)

    validation_seeds = [args.seed + 1_400_000 + 10_000 * i for i in range(5)]
    validation_rows = []
    for name, config in (("v3", base), ("v5", final_config)):
        generated = simulate_features(config, validation_seeds, 512)
        validation_rows.append(
            {"model": name, **evaluate(generated, real, validation, calibration)}
        )
    validation_table = pd.DataFrame(validation_rows)
    validation_table.to_csv(output / "development_validation.csv", index=False)

    temporal_rows = []
    for name, config in (("v3", base), ("v5", final_config)):
        simulated_time, simulated_curve = population_mean_temporal_curve(
            config, validation_seeds, 512
        )
        real_selected = np.isin(np.round(archive["time_ms"], 8), np.round(simulated_time, 8))
        real_curve = observations[validation][:, real_selected].mean(axis=(0, 2))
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
        output / "development_temporal_sanity.csv", index=False
    )

    profile = json.loads(Path(args.profile).read_text())
    profile["hierarchical_sensitivity"]["device_log_sd"] = selected["device_sd"]
    profile["hierarchical_sensitivity"]["event_log_sd"] = selected["event_sd"]
    profile["profile_name"] = "google_general_spatial_v5"
    profile["device_variability_calibration_provenance"] = {
        "selection_data": "MAIN calibration recordings only",
        "calibration_events": int(len(calibration)),
        "calibration_recordings": int(metadata.iloc[calibration].dataset.nunique()),
        "selected_candidate": selected_name,
        "selection_rule": "lowest complexity within one SE of minimum grouped-CV score",
        "validation_used_for_selection": False,
        "test_split_evaluated": False,
        "new_spatial_templates_or_qubit_parameters": 0,
        "excluded_main_channel_zero_based": args.excluded_main_channel,
        "channel_mapping_status": "assumed from public column order; extra channel unidentified",
    }
    profile_path = Path(args.output_profile)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    order = summary.sort_values("mean_score")
    axes[0].errorbar(
        order.mean_score, np.arange(len(order)), xerr=order.score_se, fmt="o"
    )
    axes[0].set_yticks(np.arange(len(order)), order.name)
    axes[0].axvline(threshold, color="tab:red", linestyle="--")
    axes[0].set(title="Calibration recording-group CV", xlabel="relative error (v3 = 1)")
    validation_table.set_index("model")[[
        "map_energy", "pairwise_energy"
    ]].plot.bar(ax=axes[1], rot=0)
    axes[1].set(title="Development validation", ylabel="distance", xlabel="")
    fig.savefig(output / "google_device_variability_v5.png", dpi=180)
    plt.close(fig)

    v3 = validation_table.set_index("model").loc["v3"]
    v5 = validation_table.set_index("model").loc["v5"]
    changes = {
        name: float(100 * (1 - v5[name] / v3[name]))
        for name in SCORE_METRICS
    }
    report = {
        "profile": str(profile_path),
        "selected_candidate": selected_name,
        "selected_device_log_sd": selected["device_sd"],
        "selected_event_log_sd": selected["event_sd"],
        "development_validation_percent_improvement": changes,
        "development_validation": validation_table.to_dict(orient="records"),
        "test_split_evaluated": False,
        "main_channel_mapping_assumption": {
            "excluded_zero_based_channel": args.excluded_main_channel,
            "status": "assumed from public column order; extra channel unidentified",
        },
        "validity_guards": [
            "Candidates are selected using calibration recordings only.",
            "All candidates use identical simulation-bank sizes and seeds.",
            "No event template, epicenter, or new per-qubit parameter is learned.",
            "The change only reduces excess random device-to-device variability for a same-device Google generator.",
            "Validation is not used for selection and is not claimed as a new blind test.",
            "Spatial claims are conditional on the explicit MAIN channel-mapping assumption.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary.sort_values("mean_score").to_string(index=False))
    print("\nSelected:", selected_name)
    print("\nDevelopment validation:\n", validation_table.to_string(index=False))
    print("\nPercent improvement:\n", json.dumps(changes, indent=2))


if __name__ == "__main__":
    main()
