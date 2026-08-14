#!/usr/bin/env python3
"""Create a leakage-resistant MAIN temporal profile from calibration datasets only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from evaluate_main_event_bank import decay_tau, temporal_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_strong_events.csv")
    parser.add_argument("--output-profile", default="profiles/google_main_calibrated.json")
    parser.add_argument("--output-split", default="real_event_bank/main_dataset_split.csv")
    parser.add_argument("--output-features", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--seed", type=int, default=20260815)
    args = parser.parse_args()

    archive = np.load(args.bank)
    metadata = pd.read_csv(args.metadata)
    features = temporal_features(archive["observations"], archive["time_ms"])
    metadata["observed_peak_0_5ms_fraction"] = features["peak_0_5ms"]
    metadata["observed_decay_tau_ms"] = decay_tau(features)

    dataset_ids = np.arange(91)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(dataset_ids)
    split_map = {}
    for split, identifiers in (
        ("calibration", dataset_ids[:60]),
        ("validation", dataset_ids[60:75]),
        ("test", dataset_ids[75:]),
    ):
        split_map.update({int(identifier): split for identifier in identifiers})
    split_table = pd.DataFrame(
        {"dataset": np.arange(91), "split": [split_map[x] for x in range(91)]}
    )
    metadata["split"] = metadata.dataset.map(split_map)
    calibration = metadata[metadata.split == "calibration"].copy()
    if len(calibration) == 0:
        raise ValueError("calibration split has no events")

    event_baseline_logit = logit(
        np.clip(calibration.baseline_error_fraction.to_numpy(), 1e-4, 1 - 1e-4)
    )
    run_means = calibration.assign(baseline_logit=event_baseline_logit).groupby(
        "dataset"
    ).baseline_logit.mean()
    run_lookup = calibration.dataset.map(run_means).to_numpy()
    within_residual = event_baseline_logit - run_lookup
    peak_logit = logit(
        np.clip(calibration.observed_peak_0_5ms_fraction.to_numpy(), 1e-4, 1 - 1e-4)
    )
    log_decay = np.log(calibration.observed_decay_tau_ms.to_numpy())
    transformed = np.c_[event_baseline_logit, peak_logit, log_decay]

    counts = calibration.groupby("dataset").size().astype(int)
    profile = {
        "profile_name": "google_main_calibrated_on_60_grouped_datasets",
        "calibration_provenance": {
            "dataset_count": 60,
            "event_count": len(calibration),
            "split_seed": args.seed,
            "validation_and_test_features_used": False,
        },
        "time": {"start_ms": -20.0, "end_ms": 100.0, "dt_ms": 0.1},
        "strength": {
            "prompt_fraction": [0.80, 1.0],
            "rise_time_ms": [0.05, 0.5],
            "peak_time_ms": [0.0, 0.8],
        },
        "run_hierarchy": {
            "enabled": True,
            "events_per_run_choices": counts.tolist(),
            "baseline_logit_mean": float(run_means.mean()),
            "baseline_run_logit_sd": float(run_means.std(ddof=1)),
            "baseline_event_logit_sd": float(np.std(within_residual, ddof=1)),
        },
        "temporal_population": {
            "enabled": True,
            "variables": ["baseline_logit", "peak_logit", "log_decay_time_ms"],
            "joint_transformed_mean": transformed.mean(axis=0).tolist(),
            "joint_transformed_covariance": np.cov(transformed.T).tolist(),
            "peak_fraction_bounds": [0.15, 0.98],
            "decay_time_bounds_ms": [2.0, 100.0],
        },
    }

    for path in (Path(args.output_profile), Path(args.output_split), Path(args.output_features)):
        path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_profile).write_text(json.dumps(profile, indent=2) + "\n")
    split_table.to_csv(args.output_split, index=False)
    metadata.to_csv(args.output_features, index=False)
    print(metadata.groupby("split").agg(datasets=("dataset", "nunique"), events=("real_event_id", "size")))
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
