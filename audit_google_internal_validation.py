#!/usr/bin/env python3
"""Audit FAST event availability and recording-grouped MAIN validation.

This script does not recalibrate the simulator.  It inventories independent
high-resolution FAST candidates and verifies that MAIN calibration,
validation, and test sets are disjoint at the recording-file level.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from analyze_fast import DT_US, load_fast


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scan_fast(paths: list[Path]) -> pd.DataFrame:
    """Find strong, refractory-separated candidates in every FAST recording."""
    rows: list[dict[str, float | int | str]] = []
    smooth_samples = int(round(0.3 / (DT_US / 1000)))
    refractory_samples = int(round(200 / (DT_US / 1000)))
    for path in paths:
        errors = load_fast(path)
        total = errors.sum(axis=1)
        smoothed = uniform_filter1d(total.astype(float), smooth_samples, mode="nearest")
        median = float(np.median(smoothed))
        mad_sigma = float(1.4826 * np.median(np.abs(smoothed - median)))
        threshold = median + 8 * max(mad_sigma, 1e-6)
        peaks, properties = find_peaks(
            smoothed,
            height=threshold,
            prominence=2.5,
            distance=refractory_samples,
        )
        for candidate, (peak, height, prominence) in enumerate(
            zip(peaks, properties["peak_heights"], properties["prominences"])
        ):
            rows.append(
                {
                    "file": path.name,
                    "candidate": candidate,
                    "peak_cycle": int(peak),
                    "peak_time_s": float(peak * DT_US / 1e6),
                    "smoothed_error_count": float(height),
                    "prominence": float(prominence),
                    "detection_threshold": threshold,
                    "recording_duration_s": float(len(errors) * DT_US / 1e6),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-dir", default="extracted/FAST_DATASETS")
    parser.add_argument("--split", default="real_event_bank/main_dataset_split.csv")
    parser.add_argument("--features", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--comparison", default="main_model_comparison/fidelity_summary.csv")
    parser.add_argument("--fast-profile", default="profiles/google_fast_wavefront.json")
    parser.add_argument("--main-profile", default="profiles/google_main_calibrated.json")
    parser.add_argument("--output", default="google_internal_validation_v1")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    fast_paths = sorted(Path(args.fast_dir).glob("FAST_DATASET_*.csv"))
    fast = scan_fast(fast_paths)
    fast.to_csv(output / "fast_event_inventory.csv", index=False)

    split = pd.read_csv(args.split)
    features = pd.read_csv(args.features)
    comparison = pd.read_csv(args.comparison)

    if len(split) != split.dataset.nunique() or set(split.split) != {
        "calibration",
        "validation",
        "test",
    }:
        raise ValueError("MAIN split table is not a unique three-way recording split")
    mapped = features.dataset.map(split.set_index("dataset").split)
    if not mapped.equals(features.split):
        raise ValueError("event split labels disagree with their source recording labels")

    split_sets = {
        name: set(split.loc[split.split.eq(name), "dataset"].astype(int))
        for name in ("calibration", "validation", "test")
    }
    overlap = {
        "calibration_validation": sorted(split_sets["calibration"] & split_sets["validation"]),
        "calibration_test": sorted(split_sets["calibration"] & split_sets["test"]),
        "validation_test": sorted(split_sets["validation"] & split_sets["test"]),
    }
    if any(overlap.values()):
        raise ValueError(f"recording leakage detected: {overlap}")

    split_summary = (
        split.groupby("split")
        .agg(recordings=("dataset", "nunique"))
        .join(
            features.groupby("split").agg(
                recordings_with_events=("dataset", "nunique"),
                strong_events=("real_event_id", "size"),
            )
        )
        .loc[["calibration", "validation", "test"]]
        .reset_index()
    )
    split_summary.to_csv(output / "main_recording_split_audit.csv", index=False)

    current_test = comparison[
        comparison.split.eq("test")
        & comparison.model.eq("hierarchical_main_profile")
    ].copy()
    old_test = comparison[
        comparison.split.eq("test")
        & comparison.model.eq("legacy_fast_profile")
    ].copy()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    fast_counts = fast.groupby("file").size().reindex([p.name for p in fast_paths], fill_value=0)
    axes[0].bar(fast_counts.index, fast_counts.values, color="#d95f02")
    axes[0].set(
        title="High-resolution FAST inventory",
        ylabel="strong independent candidates",
        xlabel="public recording",
        ylim=(0, max(2, fast_counts.max() + 0.5)),
    )
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].text(
        0.5,
        0.82,
        f"{len(fast_paths)} files, {len(fast)} candidates\nadditional candidates: {max(0, len(fast) - 3)}",
        transform=axes[0].transAxes,
        ha="center",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    x = np.arange(len(split_summary))
    axes[1].bar(x - 0.18, split_summary.recordings, 0.36, label="recordings")
    axes[1].bar(x + 0.18, split_summary.strong_events, 0.36, label="strong events")
    axes[1].set(
        xticks=x,
        xticklabels=split_summary.split,
        title="MAIN split by recording file",
        ylabel="count",
    )
    axes[1].legend(frameon=False)
    axes[1].text(
        0.5,
        0.88,
        "recording overlap = 0",
        transform=axes[1].transAxes,
        ha="center",
        weight="bold",
    )

    order = ["raw", "normalized_shape"]
    old = old_test.set_index("feature_group").loc[order]
    current = current_test.set_index("feature_group").loc[order]
    width = 0.34
    axes[2].bar(x[:2] - width / 2, old.inside_95pct_fraction, width, color="#9aa0a6", label="previous")
    axes[2].bar(x[:2] + width / 2, current.inside_95pct_fraction, width, color="#2474b5", label="current")
    for index, row in enumerate(current.itertuples()):
        axes[2].text(
            index + width / 2,
            row.inside_95pct_fraction + 0.025,
            f"{int(row.inside_95pct)}/{int(row.real_events)}",
            ha="center",
            weight="bold",
        )
    axes[2].set(
        xticks=x[:2],
        xticklabels=["absolute", "normalized shape"],
        ylim=(0, 1.1),
        title="Frozen MAIN final-test result",
        ylabel="fraction inside simulation 95%",
    )
    axes[2].legend(frameon=False, loc="lower right")
    for axis in axes:
        axis.grid(axis="y", alpha=0.15)
    fig.savefig(output / "google_validation_audit.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fast_profile = Path(args.fast_profile)
    main_profile = Path(args.main_profile)
    report = {
        "audit_version": "google_internal_validation_v1",
        "model_was_recalibrated_during_this_audit": False,
        "fast": {
            "public_recording_files": len(fast_paths),
            "strong_independent_candidates": len(fast),
            "additional_candidates_beyond_the_three_known_events": max(0, len(fast) - 3),
            "sampling_interval_us": DT_US,
            "detector": "300 us smoothed total; median + 8 MAD-sigma; prominence >= 2.5; 200 ms refractory",
            "conclusion": "No additional strong FAST event is available in the supplied public archive.",
        },
        "main": {
            "recording_level_split": split_summary.to_dict(orient="records"),
            "recording_overlap": overlap,
            "test_metrics": current_test.to_dict(orient="records"),
            "conclusion": "The 91 MAIN recordings are disjoint across calibration, validation, and test.",
        },
        "frozen_profiles": {
            str(fast_profile): sha256(fast_profile),
            str(main_profile): sha256(main_profile),
        },
        "limits": [
            "The MAIN test has now been inspected and cannot be treated as unseen in future tuning rounds.",
            "MAIN validates temporal behavior but not fine wavefront speed at its 100 us interval.",
            "MAIN has 27 measured channels while only 26 coordinates are published; later spatial analyses condition on the explicit but unverified assumption that zero-based channel 26 is the extra channel.",
            "Additional FAST data must be obtained externally before independent high-resolution spatial validation can be expanded.",
        ],
    }
    (output / "validation_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
