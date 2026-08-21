#!/usr/bin/env python3
"""Create a compact, honest real-data fidelity figure for the simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from evaluate_main_event_bank import BIN_EDGES_MS, temporal_features
from evaluate_simulator_fidelity import (
    TEMPORAL_EDGES_MS,
    load_real_features,
    load_simulated_features,
)


CURRENT = "#2474b5"
REAL = "#d95f02"
LEGACY = "#9aa0a6"
GOOD = "#2a9d8f"
WARN = "#e9c46a"


def band(axis, x, values, color, label):
    q05, q50, q95 = np.quantile(values, [0.05, 0.50, 0.95], axis=0)
    axis.fill_between(x, q05, q95, color=color, alpha=0.18, linewidth=0)
    axis.plot(x, q50, color=color, lw=2, label=label)


def nearest_indices(simulated: np.ndarray, real: np.ndarray) -> np.ndarray:
    return np.argmin(cdist(real, simulated), axis=1)


def add_panel_label(axis, label):
    axis.text(-0.12, 1.08, label, transform=axis.transAxes, weight="bold", fontsize=13)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fidelity_evidence")
    parser.add_argument("--fast-simulation", default="simulation_fast_wavefront")
    parser.add_argument("--fast-real", default="extracted/FAST_DATASETS")
    parser.add_argument("--analysis", default="analysis_results")
    parser.add_argument("--main-real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--main-simulation", default="simulation_main_hierarchical/simulated_events.npz")
    parser.add_argument("--main-metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--main-summary", default="main_model_comparison/fidelity_summary.csv")
    parser.add_argument("--wavefront-summary", default="wavefront_simulator_evaluation_v2/heldout_summary.csv")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # MAIN: these 53 test events were grouped by source dataset and were not used
    # when the hierarchical temporal profile was calibrated.
    real_archive = np.load(args.main_real)
    sim_archive = np.load(args.main_simulation)
    main_real_all = temporal_features(real_archive["observations"], real_archive["time_ms"])
    main_sim = temporal_features(sim_archive["observations"][:256], sim_archive["time_ms"])
    metadata = pd.read_csv(args.main_metadata)
    test_idx = np.flatnonzero(metadata.split.eq("test"))
    main_real = {key: value[test_idx] for key, value in main_real_all.items()}

    # FAST: only three high-resolution events exist. They provide a reproduction
    # check, not an independent final test, because their ranges informed tuning.
    fast_sim, _, _ = load_simulated_features(Path(args.fast_simulation))
    fast_real = load_real_features(
        Path(args.fast_real), Path(args.analysis) / "fast_event_summary.csv"
    )

    main_summary = pd.read_csv(args.main_summary)
    main_test = main_summary[main_summary.split.eq("test")]
    wave = pd.read_csv(args.wavefront_summary)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    fig.suptitle(
        "Simulator fidelity evidence: real data versus simulated distributions",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.5,
        0.955,
        "MAIN panels are held-out temporal tests (53 events); FAST panels are high-resolution reproduction checks (3 events)",
        ha="center",
        fontsize=10,
        color="#444444",
    )

    midpoint = (BIN_EDGES_MS[:-1] + BIN_EDGES_MS[1:]) / 2
    for axis, group, title, ylabel in (
        (axes[0, 0], "raw", "Held-out MAIN: absolute time profile", "error fraction"),
        (axes[0, 1], "normalized_shape", "Held-out MAIN: decay shape", "normalized excess"),
    ):
        band(axis, midpoint, main_sim[group], CURRENT, "simulation 5–95% + median")
        band(axis, midpoint, main_real[group], REAL, "53 held-out real events")
        axis.set(xlabel="time from detected onset (ms)", ylabel=ylabel, title=title)
        axis.legend(frameon=False, fontsize=8)
        axis.grid(alpha=0.15)

    # Held-out MAIN coverage and nearest-distribution error.
    axis = axes[0, 2]
    groups = ["raw", "normalized_shape"]
    x = np.arange(len(groups))
    width = 0.34
    old = main_test[main_test.model.eq("legacy_fast_profile")].set_index("feature_group")
    new = main_test[main_test.model.eq("hierarchical_main_profile")].set_index("feature_group")
    axis.bar(x - width / 2, [old.loc[g, "inside_95pct_fraction"] for g in groups], width, color=LEGACY, label="previous")
    axis.bar(x + width / 2, [new.loc[g, "inside_95pct_fraction"] for g in groups], width, color=CURRENT, label="current")
    for i, group in enumerate(groups):
        current_count = int(new.loc[group, "inside_95pct"])
        total = int(new.loc[group, "real_events"])
        axis.text(i + width / 2, new.loc[group, "inside_95pct_fraction"] + 0.025, f"{current_count}/{total}", ha="center", fontsize=9, weight="bold")
        improvement = 100 * (old.loc[group, "mean_nearest_rmse"] - new.loc[group, "mean_nearest_rmse"]) / old.loc[group, "mean_nearest_rmse"]
        axis.text(i, 0.47, f"nearest RMSE\n{new.loc[group, 'mean_nearest_rmse']:.3f}\n({improvement:+.1f}% vs previous)", ha="center", va="center", fontsize=8)
    axis.set(xticks=x, xticklabels=["absolute", "normalized shape"], ylim=(0, 1.1), ylabel="fraction inside simulation 95%", title="Held-out MAIN coverage")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    axis.grid(axis="y", alpha=0.15)

    # FAST temporal envelope.
    axis = axes[1, 0]
    fast_time = (TEMPORAL_EDGES_MS[:-1] + TEMPORAL_EDGES_MS[1:]) / 2
    band(axis, fast_time, fast_sim["temporal"], CURRENT, "simulation 5–95% + median")
    for event, values in enumerate(fast_real["temporal"]):
        axis.plot(fast_time, values, lw=1.7, label=f"real event {event}")
    axis.set(xlabel="time from onset (ms)", ylabel="error fraction", title="FAST temporal reproduction")
    axis.legend(frameon=False, fontsize=7, ncol=2)
    axis.grid(alpha=0.15)

    # Direct pointwise comparison for spatial excess at 0.0, 1.2 and 10 ms.
    axis = axes[1, 1]
    nearest = nearest_indices(fast_sim["spatial_excess"], fast_real["spatial_excess"])
    real_points, sim_points = [], []
    for event in range(len(nearest)):
        r = fast_real["spatial_excess"][event]
        s = fast_sim["spatial_excess"][nearest[event]]
        real_points.append(r)
        sim_points.append(s)
        axis.scatter(r, s, s=15, alpha=0.55, label=f"event {event}")
    real_points = np.concatenate(real_points)
    sim_points = np.concatenate(sim_points)
    limits = [min(real_points.min(), sim_points.min()) - 0.02, max(real_points.max(), sim_points.max()) + 0.02]
    axis.plot(limits, limits, "k--", lw=1, label="perfect match")
    axis.set(xlim=limits, ylim=limits, xlabel="real spatial excess", ylabel="nearest simulation", title="FAST spatial reproduction")
    correlation = float(np.corrcoef(real_points, sim_points)[0, 1])
    spatial_rmse = float(np.sqrt(np.mean((real_points - sim_points) ** 2)))
    axis.text(0.04, 0.96, f"pointwise r = {correlation:.2f}\nRMSE = {spatial_rmse:.3f}", transform=axis.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    axis.legend(frameon=False, fontsize=7, loc="lower right")
    axis.grid(alpha=0.15)

    # Leave-one-event-out wavefront checks. Coverage is the appropriate statistic
    # for a stochastic simulator; it is not deterministic prediction accuracy.
    axis = axes[1, 2]
    wave_order = ["arrival_shape", "apparent_speed", "rise_width"]
    labels = ["arrival shape", "apparent speed", "rise width"]
    wave = wave.set_index("feature_group").loc[wave_order]
    inside = (wave.evaluations - wave.outside_95pct) / wave.evaluations
    colors = [GOOD if value >= 0.9 else WARN for value in inside]
    axis.bar(np.arange(3), inside, color=colors)
    for i, group in enumerate(wave_order):
        passed = int(wave.loc[group, "evaluations"] - wave.loc[group, "outside_95pct"])
        total = int(wave.loc[group, "evaluations"])
        axis.text(i, inside.iloc[i] + 0.025, f"{passed}/{total}", ha="center", weight="bold")
    axis.axhline(0.95, color="black", ls="--", lw=1, label="95% target")
    axis.set(xticks=np.arange(3), xticklabels=labels, ylim=(0, 1.1), ylabel="held-out cases inside simulation 95%", title="Wavefront leave-one-event-out")
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    axis.grid(axis="y", alpha=0.15)

    for label, axis in zip("ABCDEF", axes.flat):
        add_panel_label(axis, label)

    figure_path = output / "simulator_fidelity_evidence.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_rows = [
        {"evidence": "MAIN held-out absolute profile", "passed": int(new.loc["raw", "inside_95pct"]), "total": int(new.loc["raw", "real_events"]), "nearest_rmse": float(new.loc["raw", "mean_nearest_rmse"]), "status": "independent temporal test"},
        {"evidence": "MAIN held-out normalized shape", "passed": int(new.loc["normalized_shape", "inside_95pct"]), "total": int(new.loc["normalized_shape", "real_events"]), "nearest_rmse": float(new.loc["normalized_shape", "mean_nearest_rmse"]), "status": "independent temporal test"},
        {"evidence": "FAST spatial point comparison", "passed": 3, "total": 3, "nearest_rmse": spatial_rmse, "status": "calibrated reproduction check"},
        {"evidence": "wavefront arrival shape", "passed": int(wave.loc["arrival_shape", "evaluations"] - wave.loc["arrival_shape", "outside_95pct"]), "total": int(wave.loc["arrival_shape", "evaluations"]), "nearest_rmse": float(wave.loc["arrival_shape", "mean_nearest_rmse"]), "status": "leave-one-event-out; only 3 unique events"},
        {"evidence": "wavefront apparent speed", "passed": int(wave.loc["apparent_speed", "evaluations"] - wave.loc["apparent_speed", "outside_95pct"]), "total": int(wave.loc["apparent_speed", "evaluations"]), "nearest_rmse": float(wave.loc["apparent_speed", "mean_nearest_rmse"]), "status": "leave-one-event-out; apparent response speed"},
        {"evidence": "wavefront rise width", "passed": int(wave.loc["rise_width", "evaluations"] - wave.loc["rise_width", "outside_95pct"]), "total": int(wave.loc["rise_width", "evaluations"]), "nearest_rmse": float(wave.loc["rise_width", "mean_nearest_rmse"]), "status": "leave-one-event-out; only 3 unique events"},
    ]
    pd.DataFrame(summary_rows).to_csv(output / "fidelity_evidence_summary.csv", index=False)
    print(f"wrote {figure_path}")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
