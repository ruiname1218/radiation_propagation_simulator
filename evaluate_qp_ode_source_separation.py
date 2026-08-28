#!/usr/bin/env python3
"""Calibration/validation-only comparison of QP-ODE source lifetime choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

from evaluate_main_event_bank import BIN_EDGES_MS, decay_tau, temporal_features
from evaluate_simulator_fidelity import raw_rmse_test


MODEL_PATHS = {
    "legacy coupled": Path(
        "qp_ode_source_separation_experiment/simulation_legacy"
        "/simulated_events.npz"
    ),
    "separate source, variable rates": Path(
        "qp_ode_source_separation_experiment/simulation_separated_variable_rates"
        "/simulated_events.npz"
    ),
    "separate source, fixed rates": Path(
        "qp_ode_source_separation_experiment/simulation_separated_fixed_rates"
        "/simulated_events.npz"
    ),
}


def finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    selected = np.isfinite(left) & np.isfinite(right)
    finite_left = left[selected]
    finite_right = right[selected]
    if (
        selected.sum() < 3
        or np.ptp(finite_left) <= 1e-12 * max(1.0, np.abs(finite_left).max())
        or np.ptp(finite_right)
        <= 1e-12 * max(1.0, np.abs(finite_right).max())
    ):
        return float("nan")
    return float(spearmanr(finite_left, finite_right).statistic)


def load_simulation(path: Path) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    archive = np.load(path)
    features = temporal_features(archive["observations"], archive["time_ms"])
    truth = pd.read_csv(path.parent / "true_parameters.csv")
    return features, truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument(
        "--metadata", default="real_event_bank/main_temporal_features.csv"
    )
    parser.add_argument(
        "--output", default="qp_ode_source_separation_experiment"
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(args.metadata)
    real_archive = np.load(args.real)
    real_by_split: dict[str, dict[str, np.ndarray]] = {}
    for split in ("calibration", "validation"):
        indices = np.flatnonzero(metadata.split.eq(split))
        real_by_split[split] = temporal_features(
            real_archive["observations"][indices], real_archive["time_ms"]
        )

    models: dict[str, dict[str, np.ndarray]] = {}
    truths: dict[str, pd.DataFrame] = {}
    for label, path in MODEL_PATHS.items():
        models[label], truths[label] = load_simulation(path)

    fidelity_rows = []
    for split, real in real_by_split.items():
        real_ids = metadata.loc[metadata.split.eq(split), "real_event_id"].to_numpy()
        for model_name, simulated in models.items():
            for feature_group in ("raw", "normalized_shape"):
                event_result = raw_rmse_test(
                    simulated[feature_group], real[feature_group], k=5
                )
                event_result["real_event_id"] = real_ids
                event_result["split"] = split
                event_result["model"] = model_name
                event_result["feature_group"] = feature_group
                fidelity_rows.append(event_result)
    fidelity = pd.concat(fidelity_rows, ignore_index=True)
    fidelity.to_csv(output / "event_level_comparison.csv", index=False)

    summary = (
        fidelity.groupby(["split", "model", "feature_group"], sort=False)
        .agg(
            real_events=("real_event_id", "size"),
            inside_95pct=("outside_simulation_95pct", lambda x: int((~x).sum())),
            mean_nearest_rmse=("nearest_rmse", "mean"),
            median_nearest_rmse=("nearest_rmse", "median"),
        )
        .reset_index()
    )
    summary["inside_95pct_fraction"] = summary.inside_95pct / summary.real_events
    summary.to_csv(output / "feature_fidelity_summary.csv", index=False)

    scalar_rows = []
    simulated_scalars = {
        name: {
            "baseline error fraction": values["baseline"],
            "peak error fraction": values["peak_0_5ms"],
            "decay tau (ms)": decay_tau(values),
        }
        for name, values in models.items()
    }
    for split, real in real_by_split.items():
        real_scalars = {
            "baseline error fraction": real["baseline"],
            "peak error fraction": real["peak_0_5ms"],
            "decay tau (ms)": decay_tau(real),
        }
        for model_name, model_values in simulated_scalars.items():
            for metric, real_values in real_scalars.items():
                simulated_values = model_values[metric]
                real_values = real_values[np.isfinite(real_values)]
                simulated_values = simulated_values[np.isfinite(simulated_values)]
                q05, q50, q95 = np.quantile(simulated_values, [0.05, 0.5, 0.95])
                scalar_rows.append(
                    {
                        "split": split,
                        "model": model_name,
                        "metric": metric,
                        "real_median": float(np.median(real_values)),
                        "simulation_median": float(q50),
                        "real_fraction_inside_simulation_90pct": float(
                            np.mean((real_values >= q05) & (real_values <= q95))
                        ),
                        "wasserstein_distance": float(
                            wasserstein_distance(real_values, simulated_values)
                        ),
                    }
                )
    scalars = pd.DataFrame(scalar_rows)
    scalars.to_csv(output / "scalar_fidelity_summary.csv", index=False)

    # Paired resampling quantifies whether the small validation differences are
    # larger than finite-event uncertainty. The test split is never included.
    bootstrap_rng = np.random.default_rng(20260826)
    bootstrap_rows = []
    validation_fidelity = fidelity[fidelity.split.eq("validation")]
    for feature_group in ("raw", "normalized_shape"):
        paired = validation_fidelity[
            validation_fidelity.feature_group.eq(feature_group)
        ].pivot(index="real_event_id", columns="model", values="nearest_rmse")
        for candidate in list(MODEL_PATHS)[1:]:
            difference = (
                paired[candidate] - paired["legacy coupled"]
            ).to_numpy(float)
            bootstrap_means = np.empty(2_000)
            for draw_index in range(len(bootstrap_means)):
                indices = bootstrap_rng.integers(0, len(difference), len(difference))
                bootstrap_means[draw_index] = difference[indices].mean()
            q025, q975 = np.quantile(bootstrap_means, [0.025, 0.975])
            bootstrap_rows.append(
                {
                    "metric": f"mean nearest RMSE: {feature_group}",
                    "candidate": candidate,
                    "candidate_minus_legacy": float(difference.mean()),
                    "bootstrap_95pct_low": float(q025),
                    "bootstrap_95pct_high": float(q975),
                    "lower_is_better": True,
                }
            )

    validation_real_tau = decay_tau(real_by_split["validation"])
    validation_real_tau = validation_real_tau[np.isfinite(validation_real_tau)]
    legacy_tau = simulated_scalars["legacy coupled"]["decay tau (ms)"]
    legacy_tau = legacy_tau[np.isfinite(legacy_tau)]
    for candidate in list(MODEL_PATHS)[1:]:
        candidate_tau = simulated_scalars[candidate]["decay tau (ms)"]
        candidate_tau = candidate_tau[np.isfinite(candidate_tau)]
        bootstrap_differences = np.empty(2_000)
        for draw_index in range(len(bootstrap_differences)):
            real_sample = validation_real_tau[
                bootstrap_rng.integers(
                    0, len(validation_real_tau), len(validation_real_tau)
                )
            ]
            # The candidate simulations share event seeds, so reuse indices for
            # a lower-variance paired model comparison.
            simulation_indices = bootstrap_rng.integers(
                0, min(len(legacy_tau), len(candidate_tau)), len(legacy_tau)
            )
            legacy_distance = wasserstein_distance(
                real_sample, legacy_tau[simulation_indices]
            )
            candidate_distance = wasserstein_distance(
                real_sample, candidate_tau[simulation_indices]
            )
            bootstrap_differences[draw_index] = candidate_distance - legacy_distance
        observed_difference = wasserstein_distance(
            validation_real_tau, candidate_tau
        ) - wasserstein_distance(validation_real_tau, legacy_tau)
        q025, q975 = np.quantile(bootstrap_differences, [0.025, 0.975])
        bootstrap_rows.append(
            {
                "metric": "decay tau Wasserstein distance (ms)",
                "candidate": candidate,
                "candidate_minus_legacy": float(observed_difference),
                "bootstrap_95pct_low": float(q025),
                "bootstrap_95pct_high": float(q975),
                "lower_is_better": True,
            }
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(output / "validation_delta_bootstrap.csv", index=False)

    identifiability_rows = []
    for model_name, truth in truths.items():
        output_tau = simulated_scalars[model_name]["decay tau (ms)"]
        source_column = (
            "qp_source_lifetime_ms"
            if "qp_source_lifetime_ms" in truth
            else "decay_time_ms"
        )
        source_lifetime = truth[source_column].to_numpy(float)
        trapping_rate = truth.qp_trapping_rate_per_us.to_numpy(float)
        recombination_rate = truth.qp_recombination_rate_per_us.to_numpy(float)
        trapping_lifetime_ms = 1.0 / trapping_rate / 1000.0
        identifiability_rows.append(
            {
                "model": model_name,
                "source_parameter": source_column,
                "source_lifetime_median_ms": float(np.median(source_lifetime)),
                "trapping_lifetime_median_ms": float(
                    np.median(trapping_lifetime_ms)
                ),
                "source_to_trapping_timescale_ratio": float(
                    np.median(source_lifetime) / np.median(trapping_lifetime_ms)
                ),
                "spearman_output_tau_vs_source_lifetime": finite_spearman(
                    output_tau, source_lifetime
                ),
                "spearman_output_tau_vs_trapping_rate": finite_spearman(
                    output_tau, trapping_rate
                ),
                "spearman_output_tau_vs_recombination_rate": finite_spearman(
                    output_tau, recombination_rate
                ),
            }
        )
    identifiability = pd.DataFrame(identifiability_rows)
    identifiability.to_csv(output / "timescale_identifiability.csv", index=False)

    colors = {
        "legacy coupled": "#4C78A8",
        "separate source, variable rates": "#F58518",
        "separate source, fixed rates": "#54A24B",
    }
    midpoint = (BIN_EDGES_MS[:-1] + BIN_EDGES_MS[1:]) / 2
    validation = real_by_split["validation"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for axis, group, ylabel, title in (
        (axes[0, 0], "raw", "error fraction", "A  Validation: absolute profile"),
        (
            axes[0, 1],
            "normalized_shape",
            "normalized excess",
            "B  Validation: decay shape",
        ),
    ):
        real_q05, real_median, real_q95 = np.quantile(
            validation[group], [0.05, 0.5, 0.95], axis=0
        )
        axis.fill_between(midpoint, real_q05, real_q95, color="#777777", alpha=0.15)
        axis.plot(midpoint, real_median, color="#222222", lw=2.5, label="real validation")
        for model_name, values in models.items():
            axis.plot(
                midpoint,
                np.median(values[group], axis=0),
                color=colors[model_name],
                lw=1.8,
                label=model_name,
            )
        axis.set(xlabel="time from onset (ms)", ylabel=ylabel, title=title)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8)

    validation_summary = summary[summary.split.eq("validation")]
    rmse = validation_summary.pivot(
        index="model", columns="feature_group", values="mean_nearest_rmse"
    ).loc[list(MODEL_PATHS)]
    x = np.arange(len(rmse))
    width = 0.36
    axes[0, 2].bar(x - width / 2, rmse.raw, width, label="absolute", color="#4C78A8")
    axes[0, 2].bar(
        x + width / 2,
        rmse.normalized_shape,
        width,
        label="shape",
        color="#ECA82C",
    )
    axes[0, 2].set(
        xticks=x,
        xticklabels=["legacy", "separate\nvariable", "separate\nfixed"],
        ylabel="mean nearest RMSE (lower is better)",
        title="C  Validation event-level error",
    )
    axes[0, 2].legend(frameon=False)
    axes[0, 2].grid(axis="y", alpha=0.2)

    decay_rows = scalars[
        scalars.split.eq("validation") & scalars.metric.eq("decay tau (ms)")
    ].set_index("model").loc[list(MODEL_PATHS)]
    axes[1, 0].bar(
        x,
        decay_rows.wasserstein_distance,
        color=[colors[name] for name in MODEL_PATHS],
    )
    axes[1, 0].set(
        xticks=x,
        xticklabels=["legacy", "separate\nvariable", "separate\nfixed"],
        ylabel="Wasserstein distance (ms; lower is better)",
        title="D  Validation decay distribution",
    )
    axes[1, 0].grid(axis="y", alpha=0.2)

    scatter_model = "separate source, variable rates"
    scatter_truth = truths[scatter_model]
    scatter_tau = simulated_scalars[scatter_model]["decay tau (ms)"]
    axes[1, 1].scatter(
        scatter_truth.qp_source_lifetime_ms,
        scatter_tau,
        s=18,
        alpha=0.55,
        color=colors[scatter_model],
    )
    rho = identifiability.set_index("model").loc[
        scatter_model, "spearman_output_tau_vs_source_lifetime"
    ]
    axes[1, 1].text(
        0.04,
        0.94,
        f"Spearman rho = {rho:.2f}",
        transform=axes[1, 1].transAxes,
        va="top",
    )
    axes[1, 1].set(
        xlabel="sampled source lifetime (ms)",
        ylabel="fitted output decay tau (ms)",
        title="E  What controls the simulated decay?",
    )
    axes[1, 1].grid(alpha=0.2)

    separated_truth = truths["separate source, variable rates"]
    timescale_data = [
        separated_truth.qp_source_lifetime_ms.to_numpy(),
        1.0 / separated_truth.qp_trapping_rate_per_us.to_numpy() / 1000.0,
    ]
    axes[1, 2].boxplot(
        timescale_data, tick_labels=["source lifetime", "1 / trapping rate"]
    )
    axes[1, 2].set_yscale("log")
    axes[1, 2].set(
        ylabel="timescale (ms, log scale)",
        title="F  ODE timescales are widely separated",
    )
    axes[1, 2].grid(axis="y", alpha=0.2)

    fig.suptitle(
        "QP-ODE source-lifetime experiment (calibration/validation only; test not evaluated)",
        fontsize=16,
        fontweight="bold",
    )
    fig.savefig(output / "source_lifetime_experiment.png", dpi=200)
    fig.savefig(output / "source_lifetime_experiment.pdf")
    plt.close(fig)

    validation_metrics = {
        row.model + " / " + row.feature_group: {
            "inside_95pct_fraction": float(row.inside_95pct_fraction),
            "mean_nearest_rmse": float(row.mean_nearest_rmse),
        }
        for row in validation_summary.itertuples()
    }
    report = {
        "experiment": "separate effective source lifetime from QP trapping/recombination",
        "selection_splits": ["calibration", "validation"],
        "test_split_evaluated": False,
        "simulated_events_per_candidate": 256,
        "common_seed": 20260825,
        "validation_feature_metrics": validation_metrics,
        "validation_decay_wasserstein_ms": {
            row.model: float(row.wasserstein_distance)
            for row in decay_rows.reset_index().itertuples()
        },
        "identifiability": identifiability.to_dict(orient="records"),
        "validation_delta_bootstrap": bootstrap.to_dict(orient="records"),
        "interpretation_limits": [
            "The independent source lifetime distribution uses only the MAIN calibration split.",
            "It is an effective source proxy, not a direct phonon-lifetime measurement.",
            "MAIN has 0.1 ms sampling, while 1/s is about 0.02 ms, so trapping is weakly identifiable from MAIN.",
            "No test-split metric is computed by this script.",
        ],
    }
    (output / "experiment_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("Validation feature metrics")
    print(validation_summary.to_string(index=False))
    print("\nValidation scalar metrics")
    print(scalars[scalars.split.eq("validation")].to_string(index=False))
    print("\nTimescale identifiability")
    print(identifiability.to_string(index=False))
    print("\nValidation differences versus legacy (bootstrap)")
    print(bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
