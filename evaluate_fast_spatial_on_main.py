#!/usr/bin/env python3
"""Zero-shot transfer of the frozen Google FAST spatial profile to MAIN events.

The latent FAST spatial model is not fitted to MAIN here.  We only change the
observation cadence to 100 us, align both datasets to the same 1 ms-smoothed
peak convention, remove each event's pre-event baseline, and exclude the one
MAIN channel that has no published coordinate.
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
from scipy.stats import binomtest, wasserstein_distance

from analyze_fast import COORDS, fit_radial
from evaluate_simulator_fidelity import raw_rmse_test
from simulate_events import load_config, simulate


WINDOWS_MS = [(0.0, 0.5), (0.5, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 10.0)]
WINDOW_LABELS = ["0-0.5", "0.5-1.5", "1.5-3", "3-5", "5-10"]
PAIR_BINS_MM = np.asarray([0.0, 1.1, 1.6, 2.3, 3.2, 4.5, 10.0])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mapped_main_observations(
    observations: np.ndarray, excluded_channel: int = 26
) -> np.ndarray:
    """Map 27-channel MAIN data to the published 26-coordinate layout.

    The public files do not identify which one of the 27 measured channels lacks
    a published coordinate. The historical analysis assumes zero-based channel
    26 is the undocumented channel; exposing the choice makes that assumption
    auditable and allows sensitivity analyses with alternative exclusions.
    """
    if observations.ndim != 3 or observations.shape[2] != 27:
        raise ValueError(f"expected event x time x 27 MAIN observations, got {observations.shape}")
    if not 0 <= excluded_channel < observations.shape[2]:
        raise ValueError("excluded MAIN channel must be between 0 and 26")
    return np.delete(observations, excluded_channel, axis=2)


def cluster_bootstrap_coverage_interval(
    outside: np.ndarray,
    dataset_ids: np.ndarray,
    *,
    seed: int,
    replicates: int = 10_000,
) -> tuple[float, float]:
    """Return a recording-cluster bootstrap interval for event-weighted coverage."""
    inside = ~np.asarray(outside, dtype=bool)
    dataset_ids = np.asarray(dataset_ids)
    unique = np.unique(dataset_ids)
    if len(unique) == 0:
        return np.nan, np.nan
    cluster_values = [inside[dataset_ids == dataset] for dataset in unique]
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates)
    for replicate in range(replicates):
        sampled = rng.integers(0, len(unique), size=len(unique))
        values = np.concatenate([cluster_values[index] for index in sampled])
        estimates[replicate] = values.mean()
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)


def peak_aligned_time(observations: np.ndarray, time_ms: np.ndarray) -> np.ndarray:
    """Return one relative time vector per event using the MAIN peak convention."""
    aligned = np.empty((len(observations), len(time_ms)), dtype=np.float32)
    search = (time_ms >= -2.0) & (time_ms <= 3.0)
    search_indices = np.flatnonzero(search)
    for event_index, event in enumerate(observations):
        total = event.mean(axis=1)
        smoothed = uniform_filter1d(total, size=10, mode="nearest")
        peak = search_indices[np.argmax(smoothed[search])]
        aligned[event_index] = time_ms - time_ms[peak]
    return aligned


def spatial_features(
    observations: np.ndarray,
    time_ms: np.ndarray,
    *,
    fit_radial_descriptors: bool = True,
) -> dict[str, np.ndarray]:
    """Extract amplitude-normalized maps and source-invariant spatial summaries."""
    if observations.shape[2] != len(COORDS):
        raise ValueError(f"expected {len(COORDS)} mapped qubits, got {observations.shape[2]}")
    aligned_time = peak_aligned_time(observations, time_ms)
    pair_distance = np.linalg.norm(COORDS[:, None, :] - COORDS[None, :, :], axis=2)
    upper = np.triu_indices(len(COORDS), 1)
    upper_distance = pair_distance[upper]

    maps, pairwise, effective_radius, anisotropy = [], [], [], []
    radial_lambda, radial_beta = [], []
    aligned_peak_ms = []

    for event_index, event in enumerate(observations):
        relative = aligned_time[event_index]
        original_peak = float(time_ms[np.argmin(np.abs(relative))])
        aligned_peak_ms.append(original_peak)
        baseline_mask = relative < -3.0
        if baseline_mask.sum() < 10:
            raise ValueError("at least 10 pre-event baseline samples are required")
        baseline = event[baseline_mask].mean(axis=0)
        event_maps, event_pairwise, event_radius, event_anisotropy = [], [], [], []
        for start, end in WINDOWS_MS:
            selected = (relative >= start) & (relative < end)
            if not selected.any():
                raise ValueError(f"no samples in spatial window {start}-{end} ms")
            snapshot = event[selected].mean(axis=0)
            positive = np.maximum(snapshot - baseline, 0.0)
            weights = positive / max(positive.sum(), 1e-8)
            event_maps.extend(weights)

            semivariogram = []
            differences = np.square(weights[upper[0]] - weights[upper[1]])
            for low, high in zip(PAIR_BINS_MM[:-1], PAIR_BINS_MM[1:]):
                selected_pairs = (upper_distance >= low) & (upper_distance < high)
                semivariogram.append(float(differences[selected_pairs].mean()))
            event_pairwise.extend(semivariogram)

            if positive.sum() <= 1e-8:
                event_radius.append(0.0)
                event_anisotropy.append(1.0)
            else:
                center = (weights[:, None] * COORDS).sum(axis=0)
                delta = COORDS - center
                covariance = (delta * weights[:, None]).T @ delta
                eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 1e-8)
                event_radius.append(float(np.sqrt(eigenvalues.sum())))
                event_anisotropy.append(float(np.sqrt(eigenvalues[-1] / eigenvalues[0])))

        if fit_radial_descriptors:
            early = (relative >= 0.0) & (relative < 2.0)
            fit = fit_radial(event[early].sum(axis=0), int(early.sum()), baseline)
        else:
            fit = {"lambda_mm": np.nan, "beta": np.nan}
        maps.append(event_maps)
        pairwise.append(event_pairwise)
        effective_radius.append(event_radius)
        anisotropy.append(event_anisotropy)
        radial_lambda.append(fit["lambda_mm"])
        radial_beta.append(fit["beta"])

    return {
        "map_shape": np.asarray(maps),
        "pairwise_structure": np.asarray(pairwise),
        "effective_radius_mm": np.asarray(effective_radius),
        "anisotropy": np.asarray(anisotropy),
        "early_lambda_mm": np.asarray(radial_lambda),
        "early_beta": np.asarray(radial_beta),
        "aligned_peak_ms": np.asarray(aligned_peak_ms),
    }


def scalar_comparison(
    simulated: dict[str, np.ndarray], real: dict[str, np.ndarray], split: str
) -> pd.DataFrame:
    rows = []
    scalar_groups = {
        "early_lambda_mm": (simulated["early_lambda_mm"], real["early_lambda_mm"]),
        "early_beta": (simulated["early_beta"], real["early_beta"]),
    }
    for window_index, label in enumerate(WINDOW_LABELS):
        scalar_groups[f"effective_radius_mm_{label}"] = (
            simulated["effective_radius_mm"][:, window_index],
            real["effective_radius_mm"][:, window_index],
        )
        scalar_groups[f"anisotropy_{label}"] = (
            simulated["anisotropy"][:, window_index],
            real["anisotropy"][:, window_index],
        )
    for metric, (simulation_values, real_values) in scalar_groups.items():
        simulation_values = simulation_values[np.isfinite(simulation_values)]
        real_values = real_values[np.isfinite(real_values)]
        q05, q50, q95 = np.quantile(simulation_values, [0.05, 0.5, 0.95])
        rows.append(
            {
                "split": split,
                "metric": metric,
                "real_count": len(real_values),
                "real_median": float(np.median(real_values)),
                "simulation_median": float(q50),
                "simulation_q05": float(q05),
                "simulation_q95": float(q95),
                "real_fraction_inside_simulation_90pct": float(
                    np.mean((real_values >= q05) & (real_values <= q95))
                ),
                "wasserstein_distance": float(
                    wasserstein_distance(real_values, simulation_values)
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_results(
    output: Path,
    simulated: dict[str, np.ndarray],
    real: dict[str, np.ndarray],
    fidelity_summary: pd.DataFrame,
    scalars: pd.DataFrame,
) -> None:
    midpoint = np.asarray([(start + end) / 2 for start, end in WINDOWS_MS])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    for values, label, color in (
        (simulated["effective_radius_mm"], "frozen FAST simulation", "tab:blue"),
        (real["effective_radius_mm"], "MAIN 315 events", "tab:orange"),
    ):
        q05, median, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
        axes[0, 0].fill_between(midpoint, q05, q95, color=color, alpha=0.18)
        axes[0, 0].plot(midpoint, median, marker="o", color=color, label=label)
    axes[0, 0].set(
        xlabel="time from 1 ms-smoothed peak (ms)",
        ylabel="effective radius (mm)",
        title="Spatial extent",
    )
    axes[0, 0].legend(frameon=False)

    axes[0, 1].hist(simulated["early_lambda_mm"], bins=30, density=True, alpha=0.55, label="FAST model")
    axes[0, 1].hist(real["early_lambda_mm"], bins=30, density=True, alpha=0.55, label="MAIN")
    axes[0, 1].set(xlabel="single-source fitted lambda (mm)", ylabel="density", title="Early radial scale")
    axes[0, 1].legend(frameon=False)

    coverage = fidelity_summary.pivot(index="split", columns="feature_group", values="inside_95pct_fraction")
    coverage.plot.bar(ax=axes[1, 0], rot=0, ylim=(0, 1.05))
    axes[1, 0].set(xlabel="", ylabel="fraction inside simulation 95%", title="Zero-shot spatial coverage")
    axes[1, 0].legend(frameon=False, fontsize=8)

    selected = scalars[
        scalars.split.eq("test")
        & scalars.metric.isin(
            ["early_lambda_mm", "early_beta", "effective_radius_mm_0-0.5", "anisotropy_0-0.5"]
        )
    ]
    axes[1, 1].bar(np.arange(len(selected)) - 0.18, selected.real_median, width=0.36, label="MAIN")
    axes[1, 1].bar(np.arange(len(selected)) + 0.18, selected.simulation_median, width=0.36, label="FAST model")
    axes[1, 1].set_xticks(np.arange(len(selected)), selected.metric, rotation=25, ha="right")
    axes[1, 1].set(title="Median spatial descriptors", ylabel="value")
    axes[1, 1].legend(frameon=False)
    fig.savefig(output / "main_spatial_zero_shot.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_fast_wavefront.json")
    parser.add_argument("--output", default="main_spatial_zero_shot")
    parser.add_argument("--simulated-events", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument(
        "--excluded-main-channel",
        type=int,
        default=26,
        help="zero-based MAIN channel excluded from the 26-coordinate mapping",
    )
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    real_archive = np.load(args.real)
    all_main = real_archive["observations"]
    real_observations = mapped_main_observations(
        all_main, args.excluded_main_channel
    )
    metadata = pd.read_csv(args.metadata)
    if len(metadata) != len(real_observations):
        raise ValueError("MAIN metadata and event bank lengths differ")

    config_path, profile_path = Path(args.config), Path(args.profile)
    config = load_config(config_path, profile_path)
    config["n_events"] = args.simulated_events
    config["seed"] = args.seed
    config["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
    config["output"]["save_probabilities"] = False
    simulated_observations, _, simulated_time, parameters, _ = simulate(config)
    parameters.to_csv(output / "simulation_true_parameters.csv", index=False)
    (output / "resolved_fast_profile_at_main_cadence.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    simulated = spatial_features(simulated_observations, simulated_time)
    real = spatial_features(real_observations, real_archive["time_ms"])
    np.savez_compressed(
        output / "spatial_features.npz",
        **{f"simulation_{key}": value for key, value in simulated.items()},
        **{f"main_{key}": value for key, value in real.items()},
    )

    event_rows = []
    for split in ("calibration", "validation", "test", "all"):
        indices = (
            np.arange(len(metadata))
            if split == "all"
            else np.flatnonzero(metadata.split.eq(split).to_numpy())
        )
        for group in ("map_shape", "pairwise_structure"):
            check = raw_rmse_test(simulated[group], real[group][indices], k=5)
            check["real_event_id"] = metadata.iloc[indices].real_event_id.to_numpy()
            check["source_dataset"] = metadata.iloc[indices].dataset.to_numpy()
            check["split"] = split
            check["feature_group"] = group
            event_rows.append(check)
    fidelity = pd.concat(event_rows, ignore_index=True)
    fidelity.to_csv(output / "event_level_fidelity.csv", index=False)
    summary = (
        fidelity.groupby(["split", "feature_group"])
        .agg(
            real_events=("real_event_id", "size"),
            inside_95pct=("outside_simulation_95pct", lambda x: int((~x).sum())),
            mean_nearest_rmse=("nearest_rmse", "mean"),
            median_outlier_percentile=("outlier_percentile", "median"),
        )
        .reset_index()
    )
    summary["inside_95pct_fraction"] = summary.inside_95pct / summary.real_events
    summary["naive_event_independence_p_value_vs_95pct_coverage"] = summary.apply(
        lambda row: binomtest(
            int(row.inside_95pct), int(row.real_events), 0.95, alternative="less"
        ).pvalue,
        axis=1,
    )
    summary["recording_clusters"] = 0
    summary["cluster_bootstrap_coverage_ci_low"] = np.nan
    summary["cluster_bootstrap_coverage_ci_high"] = np.nan
    for row_index, row in summary.iterrows():
        selected = fidelity[
            fidelity.split.eq(row.split)
            & fidelity.feature_group.eq(row.feature_group)
        ]
        lower, upper = cluster_bootstrap_coverage_interval(
            selected.outside_simulation_95pct.to_numpy(),
            selected.source_dataset.to_numpy(),
            seed=args.seed + row_index,
        )
        summary.loc[row_index, "recording_clusters"] = selected.source_dataset.nunique()
        summary.loc[row_index, "cluster_bootstrap_coverage_ci_low"] = lower
        summary.loc[row_index, "cluster_bootstrap_coverage_ci_high"] = upper
    summary.to_csv(output / "fidelity_summary.csv", index=False)
    scalar_rows = []
    for split in ("calibration", "validation", "test", "all"):
        indices = (
            np.arange(len(metadata))
            if split == "all"
            else np.flatnonzero(metadata.split.eq(split).to_numpy())
        )
        subset = {
            key: value[indices] if len(value) == len(real_observations) else value
            for key, value in real.items()
        }
        scalar_rows.append(scalar_comparison(simulated, subset, split))
    scalars = pd.concat(scalar_rows, ignore_index=True)
    scalars.to_csv(output / "descriptor_comparison.csv", index=False)
    plot_results(output, simulated, real, summary, scalars)

    test_summary = summary[summary.split == "test"]
    report = {
        "evaluation": "zero-shot transfer of frozen FAST spatial profile to MAIN",
        "fast_profile": str(profile_path),
        "fast_profile_sha256": sha256(profile_path),
        "spatial_model_was_fitted_to_main": False,
        "allowed_observation_changes": [
            "sampling interval changed to 100 us",
            "events aligned to a common 1 ms-smoothed peak",
            "per-event pre-event baseline removed",
            "positive spatial excess normalized to unit total",
            f"zero-based MAIN channel {args.excluded_main_channel} excluded",
        ],
        "main_channel_mapping_assumption": {
            "excluded_zero_based_channel": args.excluded_main_channel,
            "mapped_zero_based_channels": [
                channel for channel in range(27) if channel != args.excluded_main_channel
            ],
            "status": "assumption; the public release does not identify the extra channel",
        },
        "simulated_events": len(simulated_observations),
        "main_events": len(real_observations),
        "main_test_results": test_summary.to_dict(orient="records"),
        "limits": [
            "This validates coarse post-peak spatial shape, not sub-100-us wavefront speed.",
            "The selected 26 MAIN bit columns are assumed to follow the published 26-coordinate order; the identity of the extra channel is not documented.",
            "Event-level binomial p-values assume independence and are labeled naive; recording-cluster bootstrap coverage intervals are also reported.",
            "Positive-excess normalization removes amplitude and baseline information to isolate spatial shape.",
            "The FAST profile was designed after inspecting only three FAST events, so failure can reflect an uncertain FAST prior as well as a wrong kernel.",
            "The MAIN spatial test split is inspected for the first time by this analysis and must not be reused as a blind test after tuning.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("\n", scalars.to_string(index=False))
    print("\n", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
