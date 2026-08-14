#!/usr/bin/env python3
"""External temporal-fidelity audit against extracted MAIN real events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import wasserstein_distance

from evaluate_simulator_fidelity import raw_rmse_test


BIN_EDGES_MS = np.arange(0.0, 40.0 + 1e-9, 1.0)


def temporal_features(observations: np.ndarray, time_ms: np.ndarray) -> dict[str, np.ndarray]:
    baseline_mask = time_ms < 0
    baseline = observations[:, baseline_mask].mean(axis=(1, 2))
    profiles = []
    for start, end in zip(BIN_EDGES_MS[:-1], BIN_EDGES_MS[1:]):
        selected = (time_ms >= start) & (time_ms < end)
        profiles.append(observations[:, selected].mean(axis=(1, 2)))
    raw = np.asarray(profiles).T
    excess = raw - baseline[:, None]
    scale = np.maximum(excess[:, :10].max(axis=1), 0.02)
    normalized = excess / scale[:, None]
    return {
        "raw": raw,
        "normalized_shape": normalized,
        "baseline": baseline,
        "peak_0_5ms": raw[:, :5].max(axis=1),
        "excess": excess,
    }


def decay_tau(features: dict[str, np.ndarray]) -> np.ndarray:
    midpoint = (BIN_EDGES_MS[:-1] + BIN_EDGES_MS[1:]) / 2
    result = np.full(len(features["raw"]), np.nan)
    for event, excess in enumerate(features["excess"]):
        peak = int(np.argmax(excess[:10]))
        selected = np.arange(len(midpoint)) >= peak

        def model(t, amplitude, tau_ms):
            return amplitude * np.exp(-(t - midpoint[peak]) / tau_ms)

        try:
            parameters, _ = curve_fit(
                model,
                midpoint[selected],
                excess[selected],
                p0=[max(excess[peak], 0.02), 27.0],
                bounds=([0.0, 2.0], [1.0, 150.0]),
                maxfev=3000,
            )
            result[event] = parameters[1]
        except (RuntimeError, ValueError):
            pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--simulation", default="simulation_enhanced_v2/simulated_events.npz")
    parser.add_argument("--output", default="main_external_validation")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    real_archive = np.load(args.real)
    simulation_archive = np.load(args.simulation)
    real = temporal_features(real_archive["observations"], real_archive["time_ms"])
    simulated = temporal_features(
        simulation_archive["observations"], simulation_archive["time_ms"]
    )

    fidelity_rows = []
    for group in ("raw", "normalized_shape"):
        check = raw_rmse_test(simulated[group], real[group], k=5)
        check["feature_group"] = group
        fidelity_rows.append(check)
    fidelity = pd.concat(fidelity_rows, ignore_index=True)
    fidelity.to_csv(output / "main_temporal_fidelity.csv", index=False)

    real_tau = decay_tau(real)
    simulated_tau = decay_tau(simulated)
    scalar_rows = []
    for metric, real_values, simulated_values in (
        ("baseline_error_fraction", real["baseline"], simulated["baseline"]),
        ("peak_0_5ms_error_fraction", real["peak_0_5ms"], simulated["peak_0_5ms"]),
        ("decay_tau_ms_0_40ms_fit", real_tau, simulated_tau),
    ):
        real_values = real_values[np.isfinite(real_values)]
        simulated_values = simulated_values[np.isfinite(simulated_values)]
        q05, q50, q95 = np.quantile(simulated_values, [0.05, 0.5, 0.95])
        scalar_rows.append(
            {
                "metric": metric,
                "real_count": len(real_values),
                "real_median": np.median(real_values),
                "real_q05": np.quantile(real_values, 0.05),
                "real_q95": np.quantile(real_values, 0.95),
                "simulation_median": q50,
                "simulation_q05": q05,
                "simulation_q95": q95,
                "real_fraction_inside_simulation_90pct": np.mean(
                    (real_values >= q05) & (real_values <= q95)
                ),
                "wasserstein_distance": wasserstein_distance(real_values, simulated_values),
            }
        )
    scalars = pd.DataFrame(scalar_rows)
    scalars.to_csv(output / "main_scalar_fidelity.csv", index=False)

    midpoint = (BIN_EDGES_MS[:-1] + BIN_EDGES_MS[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for axis, group, ylabel in (
        (axes[0], "raw", "error fraction"),
        (axes[1], "normalized_shape", "normalized excess"),
    ):
        for values, label, color in (
            (simulated[group], "simulation", "tab:blue"),
            (real[group], "315 MAIN events", "tab:orange"),
        ):
            q05, median, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
            axis.fill_between(midpoint, q05, q95, color=color, alpha=0.18)
            axis.plot(midpoint, median, color=color, label=label)
        axis.set(xlabel="time from detected onset (ms)", ylabel=ylabel, title=group)
        axis.legend(frameon=False)
    fig.savefig(output / "main_temporal_fidelity.png", dpi=180)
    plt.close(fig)

    report = {
        "evaluation_type": "external temporal audit; simulator was not recalibrated to MAIN windows",
        "real_event_count": len(real["raw"]),
        "simulated_event_count": len(simulated["raw"]),
        "outside_95pct": {
            group: int(values.outside_simulation_95pct.sum())
            for group, values in fidelity.groupby("feature_group")
        },
        "inside_95pct": {
            group: int((~values.outside_simulation_95pct).sum())
            for group, values in fidelity.groupby("feature_group")
        },
        "limits": [
            "MAIN sampling is 100 us, so this audit cannot validate wavefront speed.",
            "MAIN has 27 channels but only 26 coordinates are published, so spatial maps are excluded.",
            "Only strong events selected by matched_height >= 4 are included.",
        ],
    }
    (output / "main_external_validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(scalars.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
