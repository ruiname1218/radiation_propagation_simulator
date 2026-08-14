#!/usr/bin/env python3
"""Reproduce the long-run event timing and decay statistics from compact totals."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from scipy.signal import correlate, find_peaks
from scipy.stats import kstest


DT_MS = 0.1
TEMPLATE_TAU_SAMPLES = 200  # 20 ms / 0.1 ms
TEMPLATE_LENGTH = 2_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="analysis_results/main_totals.npz")
    parser.add_argument("--output", default="analysis_results")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    archive = np.load(args.input)
    totals = archive["totals"]
    members = archive["members"]
    # MAIN contains 27 binary columns even though FAST and the paper use 26.
    errors = 27 - totals.astype(float)
    template = np.exp(-np.arange(TEMPLATE_LENGTH) / TEMPLATE_TAU_SAMPLES)
    normalization = np.dot(template, template)

    sensitivity = []
    filtered_series = []
    for x in errors:
        filtered_series.append(
            correlate(x - x.mean(), template, mode="same", method="fft") / normalization
        )
    for refractory_ms in (50, 100, 200, 500):
        count = sum(
            len(find_peaks(filtered, height=2, distance=int(refractory_ms / DT_MS))[0])
            for filtered in filtered_series
        )
        sensitivity.append(
            {
                "refractory_ms": refractory_ms,
                "event_count": count,
                "seconds_per_event": len(errors) * 60 / count,
            }
        )

    rows = []
    all_intervals = []
    for dataset, (name, x, filtered) in enumerate(zip(members, errors, filtered_series)):
        peaks, properties = find_peaks(filtered, height=2, distance=2_000)
        event_times = []
        for peak, matched_height in zip(peaks, properties["peak_heights"]):
            onset_guess = peak - TEMPLATE_LENGTH // 2
            lo, hi = max(0, onset_guess - 100), min(len(x), onset_guess + 100)
            onset = lo + int(np.argmax(uniform_filter1d(x[lo:hi], 10)))
            end = min(len(x), onset + 2_000)
            time_ms = np.arange(end - onset) * DT_MS
            observed = x[onset:end]

            def decay(t: np.ndarray, baseline: float, amplitude: float, tau_ms: float) -> np.ndarray:
                return baseline + amplitude * np.exp(-t / tau_ms)

            try:
                parameters, _ = curve_fit(
                    decay,
                    time_ms,
                    observed,
                    p0=[np.median(x), max(1, observed[:20].mean() - np.median(x)), 25],
                    bounds=([0, 0, 2], [15, 30, 100]),
                    maxfev=5_000,
                )
            except (RuntimeError, ValueError):
                parameters = [np.nan, np.nan, np.nan]
            event_times.append(onset * DT_MS / 1_000)
            rows.append(
                {
                    "dataset": dataset,
                    "file": str(name),
                    "time_s": onset * DT_MS / 1_000,
                    "matched_height": matched_height,
                    "fit_baseline_errors": parameters[0],
                    "fit_amplitude_errors": parameters[1],
                    "fit_tau_ms": parameters[2],
                }
            )
        all_intervals.extend(np.diff(event_times))

    events = pd.DataFrame(rows)
    events.to_csv(output / "main_events.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(output / "main_detection_sensitivity.csv", index=False)

    intervals = np.asarray(all_intervals)
    mean_interval = float(intervals.mean())
    ks = kstest(intervals, "expon", args=(0, mean_interval))
    strong = events[events["matched_height"] >= 4]
    summary = pd.DataFrame(
        [
            {
                "datasets": len(errors),
                "duration_s": len(errors) * 60,
                "events_at_200ms_refractory": len(events),
                "seconds_per_detected_event": len(errors) * 60 / len(events),
                "within_dataset_intervals": len(intervals),
                "mean_within_dataset_interval_s": mean_interval,
                "exponential_ks_statistic": ks.statistic,
                "exponential_ks_p_value": ks.pvalue,
                "strong_events_matched_height_ge_4": len(strong),
                "strong_event_tau_median_ms": strong["fit_tau_ms"].median(),
                "strong_event_tau_q25_ms": strong["fit_tau_ms"].quantile(0.25),
                "strong_event_tau_q75_ms": strong["fit_tau_ms"].quantile(0.75),
                "mean_baseline_errors": errors.mean(),
            }
        ]
    )
    summary.to_csv(output / "main_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    axes[0].hist(strong["fit_tau_ms"], bins=np.arange(15, 45, 1), color="tab:blue")
    axes[0].set(xlabel="fitted decay time (ms)", ylabel="events", title="Strong events")
    axes[1].hist(intervals, bins=np.arange(0, 61, 2), density=True, alpha=0.75)
    x_grid = np.linspace(0, 60, 300)
    axes[1].plot(x_grid, np.exp(-x_grid / mean_interval) / mean_interval, color="black")
    axes[1].set(xlabel="within-dataset interval (s)", ylabel="density", title="Event intervals")
    fig.savefig(output / "main_event_statistics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
