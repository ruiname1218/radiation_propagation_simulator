#!/usr/bin/env python3
"""Three-fold leave-one-real-event-out calibration of generic simulator hyperparameters.

Only distribution-level hyperparameters are selected.  No held-out qubit map or
event-specific parameter is copied into the simulator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_simulator_fidelity import compact_features, load_real_features, raw_rmse_test
from simulate_events import deep_merge, load_config, simulate


CANDIDATES = [
    {
        "prompt_label": prompt_label,
        "residual_label": residual_label,
        "device_label": device_label,
        "strength": {"prompt_fraction": prompt_range},
        "hierarchical_sensitivity": {"device_log_sd": device_sd},
        "spatial_residual": {"initial_log_sd": residual_range},
    }
    for prompt_label, prompt_range in (
        ("moderate", [0.30, 0.65]),
        ("strong", [0.55, 0.85]),
    )
    for residual_label, residual_range in (
        ("moderate", [0.15, 0.50]),
        ("strong", [0.45, 0.95]),
    )
    for device_label, device_sd in (("low", 0.12), ("high", 0.28))
]


def feature_batch(observations: np.ndarray, time_ms: np.ndarray) -> dict[str, np.ndarray]:
    rows = [compact_features(event, time_ms) for event in observations]
    return {
        group: np.asarray([row[group] for row in rows])
        for group in ("temporal", "spatial_excess")
    }


def training_score(simulated: dict[str, np.ndarray], real: dict[str, np.ndarray], indices: list[int]) -> tuple[float, float, float]:
    component_scores = {}
    for group in ("temporal", "spatial_excess"):
        check = raw_rmse_test(simulated[group], real[group][indices], k=5)
        component_scores[group] = float(check.kth_neighbor_rmse.mean())
    # Give temporal and spatial fidelity equal weight instead of allowing the
    # feature with more columns to dominate a concatenated Euclidean distance.
    score = component_scores["temporal"] + component_scores["spatial_excess"]
    return score, component_scores["temporal"], component_scores["spatial_excess"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_fast.json")
    parser.add_argument("--real-input", default="extracted/FAST_DATASETS")
    parser.add_argument("--real-results", default="analysis_results")
    parser.add_argument("--output", default="simulation_cross_validation")
    parser.add_argument("--events-per-candidate", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260814)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base = load_config(Path(args.config), Path(args.profile))
    # The evaluated features stop at 20.1 ms. A 6 us simulation grid halves the
    # calibration cost while retaining 50 samples in every 0.3 ms feature bin.
    base["time"] = {"start_ms": -0.3, "end_ms": 20.1, "dt_ms": 0.006}
    base["n_events"] = args.events_per_candidate
    base["output"]["save_probabilities"] = False
    real = load_real_features(
        Path(args.real_input), Path(args.real_results) / "fast_event_summary.csv"
    )
    event_count = len(real["temporal"])
    if event_count != 3:
        raise ValueError(f"this audit expects 3 real events, found {event_count}")

    candidate_rows, heldout_rows = [], []
    selected = []
    for heldout in range(event_count):
        training = [event for event in range(event_count) if event != heldout]
        batches = []
        for candidate_id, candidate in enumerate(CANDIDATES):
            labels = {key: value for key, value in candidate.items() if key.endswith("_label")}
            overrides = {key: value for key, value in candidate.items() if not key.endswith("_label")}
            config = deep_merge(base, overrides)
            config["seed"] = args.seed + heldout * 1000 + candidate_id
            observations, _, time_ms, _, _ = simulate(config)
            features = feature_batch(observations, time_ms)
            score, temporal_score, spatial_score = training_score(features, real, training)
            candidate_rows.append(
                {
                    "heldout_event": heldout,
                    "candidate_id": candidate_id,
                    **labels,
                    "training_score": score,
                    "training_temporal_k5_rmse": temporal_score,
                    "training_spatial_excess_k5_rmse": spatial_score,
                }
            )
            batches.append((features, config, labels, score, candidate_id))

        features, config, labels, score, candidate_id = min(batches, key=lambda item: item[3])
        selected.append({"heldout_event": heldout, "candidate_id": candidate_id, **labels})
        for group in ("temporal", "spatial_excess"):
            check = raw_rmse_test(features[group], real[group][[heldout]], k=5).iloc[0]
            heldout_rows.append(
                {
                    "heldout_event": heldout,
                    "feature_group": group,
                    "selected_candidate": candidate_id,
                    **labels,
                    "training_score": score,
                    "nearest_rmse": check.nearest_rmse,
                    "kth_neighbor_rmse": check.kth_neighbor_rmse,
                    "simulation_kth_rmse_q95": check.simulation_kth_rmse_q95,
                    "outlier_percentile": check.outlier_percentile,
                    "outside_simulation_95pct": check.outside_simulation_95pct,
                }
            )

    candidates = pd.DataFrame(candidate_rows)
    heldout = pd.DataFrame(heldout_rows)
    candidates.to_csv(output / "candidate_training_scores.csv", index=False)
    heldout.to_csv(output / "heldout_results.csv", index=False)
    report = {
        "evaluation_type": "3-fold leave-one-real-event-out hyperparameter selection",
        "events_per_candidate": args.events_per_candidate,
        "candidate_count": len(CANDIDATES),
        "selected_candidates": selected,
        "heldout_events_outside_95pct": {
            group: int(values.outside_simulation_95pct.sum())
            for group, values in heldout.groupby("feature_group")
        },
        "limitations": [
            "Only three real events are available, so each training fold has two events.",
            "Candidate ranges were designed after exploratory inspection of this dataset.",
            "This tests transfer across events on one device, not across devices or technologies.",
        ],
    }
    (output / "cross_validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(heldout.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
