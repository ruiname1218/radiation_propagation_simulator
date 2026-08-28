#!/usr/bin/env python3
"""Plot the raw Google MAIN distance--error-correlation relationship.

This is a descriptive figure only: it combines calibration, validation, and
test recordings, computes the binary Pearson correlation directly, and does
not fit any spatial model.  Confidence intervals resample complete source
recordings using precomputed sufficient statistics.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_distance_correlation import DISTANCE_EDGES_MM
from analyze_fast import COORDS


REAL_DATA = Path("real_event_bank/main_strong_events.npz")
METADATA = Path("real_event_bank/main_temporal_features.csv")
OUTPUT = Path("distance_correlation_analysis/paper_figures")
SEED = 20260820
BOOTSTRAP_REPLICATES = 2_000
BLUE = "#0072B2"
BLACK = "#202124"
LIGHT_GREY = "#D9D9D9"


def correlation_from_sufficient_statistics(
    sample_count: float,
    sums: np.ndarray,
    joint_sums: np.ndarray,
) -> np.ndarray:
    probability = sums / sample_count
    joint_probability = joint_sums / sample_count
    covariance = joint_probability - np.outer(probability, probability)
    variance = probability * (1.0 - probability)
    denominator = np.sqrt(np.outer(variance, variance))
    return np.divide(
        covariance,
        denominator,
        out=np.full_like(covariance, np.nan, dtype=float),
        where=denominator > 1e-12,
    )


def bin_pair_correlations(correlation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    upper = np.triu_indices(len(COORDS), 1)
    distance_matrix = np.linalg.norm(COORDS[:, None, :] - COORDS[None, :, :], axis=2)
    pair_distance = distance_matrix[upper]
    pair_correlation = correlation[upper]
    distance_means, correlation_means, pair_counts = [], [], []
    for low, high in zip(DISTANCE_EDGES_MM[:-1], DISTANCE_EDGES_MM[1:]):
        selected = (
            (pair_distance >= low)
            & (pair_distance < high)
            & np.isfinite(pair_correlation)
        )
        distance_means.append(float(pair_distance[selected].mean()))
        correlation_means.append(float(pair_correlation[selected].mean()))
        pair_counts.append(int(selected.sum()))
    return np.asarray(distance_means), np.asarray(correlation_means), np.asarray(pair_counts)


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    archive = np.load(REAL_DATA)
    observations = archive["observations"][:, :, : len(COORDS)].astype(float)
    time_ms = archive["time_ms"]
    metadata = pd.read_csv(METADATA)
    if len(metadata) != len(observations):
        raise ValueError("metadata and observation event counts differ")

    selected_time = (time_ms >= 0.0) & (time_ms < 10.0)
    recording_ids = metadata.dataset.to_numpy()
    unique_recordings = np.unique(recording_ids)

    # Compute sufficient statistics once for each complete source recording.
    counts, sums, joint_sums = [], [], []
    for recording in unique_recordings:
        samples = observations[recording_ids == recording][:, selected_time, :].reshape(
            -1, observations.shape[-1]
        )
        counts.append(float(len(samples)))
        sums.append(samples.sum(axis=0))
        joint_sums.append(samples.T @ samples)
    counts = np.asarray(counts)
    sums = np.asarray(sums)
    joint_sums = np.asarray(joint_sums)

    full_correlation = correlation_from_sufficient_statistics(
        counts.sum(), sums.sum(axis=0), joint_sums.sum(axis=0)
    )
    distances, measured, pair_counts = bin_pair_correlations(full_correlation)

    rng = np.random.default_rng(SEED)
    bootstrap = np.empty((BOOTSTRAP_REPLICATES, len(DISTANCE_EDGES_MM) - 1))
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled = rng.integers(0, len(unique_recordings), size=len(unique_recordings))
        correlation = correlation_from_sufficient_statistics(
            counts[sampled].sum(),
            sums[sampled].sum(axis=0),
            joint_sums[sampled].sum(axis=0),
        )
        _, bootstrap[replicate], _ = bin_pair_correlations(correlation)
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975], axis=0)

    result = pd.DataFrame(
        {
            "distance_bin": np.arange(len(distances)),
            "distance_low_mm": DISTANCE_EDGES_MM[:-1],
            "distance_high_mm": DISTANCE_EDGES_MM[1:],
            "distance_mean_mm": distances,
            "pair_count": pair_counts,
            "pearson_correlation": measured,
            "recording_bootstrap_ci_low": ci_low,
            "recording_bootstrap_ci_high": ci_high,
            "events": len(observations),
            "source_recordings": len(unique_recordings),
            "time_start_ms": 0.0,
            "time_end_ms": 10.0,
        }
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "table0_raw_google_main_distance_correlation.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(3.45, 2.8), constrained_layout=True)
    yerr = np.vstack([measured - ci_low, ci_high - measured])
    ax.errorbar(
        distances,
        measured,
        yerr=yerr,
        fmt="o",
        color=BLUE,
        markerfacecolor=BLUE,
        markeredgecolor="white",
        markeredgewidth=0.5,
        markersize=5,
        elinewidth=0.9,
        capsize=2.5,
        label="Google MAIN (measured)",
        zorder=3,
    )
    ax.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    ax.set_xlim(0.7, 6.25)
    ax.set_ylim(0.045, 0.145)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    ax.text(
        0.04,
        0.07,
        f"Direct 0/1 measurement; no fitted model\n"
        f"$N={len(observations)}$ events; $R={len(unique_recordings)}$ recordings; 0–10 ms",
        transform=ax.transAxes,
        va="bottom",
        fontsize=7.4,
        color=BLACK,
    )
    save_figure(fig, "fig0_raw_google_main_distance_correlation")
    print(result.to_string(index=False))
    print(f"Saved raw empirical figure and table to {OUTPUT}")


if __name__ == "__main__":
    main()
