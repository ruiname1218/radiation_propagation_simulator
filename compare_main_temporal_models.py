#!/usr/bin/env python3
"""Fair same-size comparison of legacy and hierarchical MAIN temporal models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from evaluate_main_event_bank import decay_tau, temporal_features
from evaluate_simulator_fidelity import raw_rmse_test


def load_features(path: Path, limit: int | None = None) -> dict[str, np.ndarray]:
    archive = np.load(path)
    observations = archive["observations"][:limit] if limit else archive["observations"]
    return temporal_features(observations, archive["time_ms"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--features", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--legacy", default="simulation_enhanced_v2/simulated_events.npz")
    parser.add_argument("--enhanced", default="simulation_main_hierarchical/simulated_events.npz")
    parser.add_argument("--legacy-label", default="legacy_fast_profile")
    parser.add_argument("--enhanced-label", default="hierarchical_main_profile")
    parser.add_argument(
        "--evaluation-label",
        default="dataset-grouped final test; same simulation count per model",
    )
    parser.add_argument("--simulated-events", type=int, default=256)
    parser.add_argument("--output", default="main_model_comparison")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    real = load_features(Path(args.real))
    metadata = pd.read_csv(args.features)
    models = {
        args.legacy_label: load_features(Path(args.legacy), args.simulated_events),
        args.enhanced_label: load_features(Path(args.enhanced), args.simulated_events),
    }
    fidelity_rows = []
    for split in ("calibration", "validation", "test"):
        indices = np.flatnonzero(metadata.split.eq(split))
        for model_name, simulated in models.items():
            for group in ("raw", "normalized_shape"):
                check = raw_rmse_test(simulated[group], real[group][indices], k=5)
                check["real_event_id"] = metadata.iloc[indices].real_event_id.to_numpy()
                check["split"] = split
                check["model"] = model_name
                check["feature_group"] = group
                fidelity_rows.append(check)
    fidelity = pd.concat(fidelity_rows, ignore_index=True)
    fidelity.to_csv(output / "event_level_comparison.csv", index=False)

    summary = (
        fidelity.groupby(["split", "model", "feature_group"])
        .agg(
            real_events=("real_event_id", "size"),
            inside_95pct=("outside_simulation_95pct", lambda x: int((~x).sum())),
            mean_nearest_rmse=("nearest_rmse", "mean"),
            median_outlier_percentile=("outlier_percentile", "median"),
        )
        .reset_index()
    )
    summary["inside_95pct_fraction"] = summary.inside_95pct / summary.real_events
    summary.to_csv(output / "fidelity_summary.csv", index=False)

    scalar_rows = []
    real_scalars = {
        "baseline_error_fraction": real["baseline"],
        "peak_0_5ms_error_fraction": real["peak_0_5ms"],
        "decay_tau_ms_0_40ms_fit": decay_tau(real),
    }
    simulated_scalars = {
        model: {
            "baseline_error_fraction": values["baseline"],
            "peak_0_5ms_error_fraction": values["peak_0_5ms"],
            "decay_tau_ms_0_40ms_fit": decay_tau(values),
        }
        for model, values in models.items()
    }
    for split in ("validation", "test"):
        indices = np.flatnonzero(metadata.split.eq(split))
        for model_name, values_by_metric in simulated_scalars.items():
            for metric, simulated_values in values_by_metric.items():
                real_values = real_scalars[metric][indices]
                real_values = real_values[np.isfinite(real_values)]
                simulated_values = simulated_values[np.isfinite(simulated_values)]
                q05, q95 = np.quantile(simulated_values, [0.05, 0.95])
                scalar_rows.append(
                    {
                        "split": split,
                        "model": model_name,
                        "metric": metric,
                        "real_median": np.median(real_values),
                        "simulation_median": np.median(simulated_values),
                        "real_fraction_inside_simulation_90pct": np.mean(
                            (real_values >= q05) & (real_values <= q95)
                        ),
                        "wasserstein_distance": wasserstein_distance(
                            real_values, simulated_values
                        ),
                    }
                )
    scalar_summary = pd.DataFrame(scalar_rows)
    scalar_summary.to_csv(output / "scalar_comparison.csv", index=False)

    test_plot = summary[summary.split == "test"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    coverage = test_plot.pivot(index="feature_group", columns="model", values="inside_95pct_fraction")
    coverage.plot.bar(ax=axes[0], ylim=(0, 1.05), rot=0, title="Held-out test coverage")
    axes[0].set(ylabel="fraction inside simulation 95%", xlabel="")
    test_scalars = scalar_summary[scalar_summary.split == "test"]
    distances = test_scalars.pivot(index="metric", columns="model", values="wasserstein_distance")
    distances.plot.bar(ax=axes[1], rot=20, title="Held-out scalar distribution distance")
    axes[1].set(ylabel="Wasserstein distance", xlabel="")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(output / "main_model_comparison.png", dpi=180)
    plt.close(fig)

    test_summary = summary[summary.split == "test"]
    report = {
        "evaluation": args.evaluation_label,
        "simulated_events_per_model": args.simulated_events,
        "models": list(models),
        "test_real_events": int(test_summary.real_events.iloc[0]),
        "test_results": test_summary.to_dict(orient="records"),
        "test_was_used_for_calibration": False,
        "warning": "Coverage and nearest RMSE must be interpreted together; broad distributions can improve coverage without reducing RMSE.",
    }
    (output / "comparison_report.json").write_text(json.dumps(report, indent=2) + "\n")
    summary_text = (
        summary.to_string(index=False)
        + "\n\nScalar comparison:\n"
        + scalar_summary.to_string(index=False)
        + "\n"
    )
    (output / "comparison_stdout.txt").write_text(summary_text)
    print(summary_text, end="")


if __name__ == "__main__":
    main()
