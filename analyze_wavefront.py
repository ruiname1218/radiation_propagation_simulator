#!/usr/bin/env python3
"""Threshold-free onset and wavefront analysis for the FAST RReCS events.

Each qubit's binary observations are fit with a binomial logistic rise.  The fitted
mid-rise times are then compared with circular ballistic, circular diffusive,
anisotropic elliptical, and source-free planar arrival-time models.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.special import expit

from analyze_fast import COORDS, DT_US, find_event, load_fast


def logistic_probability(
    time_us: np.ndarray, baseline: float, ceiling: float, t50_us: float, width_us: float
) -> np.ndarray:
    probability = baseline + (ceiling - baseline) * expit((time_us - t50_us) / width_us)
    return np.clip(probability, 1e-7, 1 - 1e-7)


def fit_qubit_rise(
    counts: np.ndarray,
    n_per_bin: int,
    time_us: np.ndarray,
    baseline: float,
    initial_parameters: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    empirical = counts / n_per_bin
    ceiling0 = float(np.clip(np.quantile(empirical, 0.9), baseline + 0.05, 0.995))
    halfway = baseline + (ceiling0 - baseline) / 2
    t500 = float(time_us[np.argmin(np.abs(empirical - halfway))])

    def objective(theta: np.ndarray) -> float:
        ceiling, t50, width = theta
        probability = logistic_probability(time_us, baseline, ceiling, t50, width)
        return float(
            -np.sum(counts * np.log(probability) + (n_per_bin - counts) * np.log1p(-probability))
        )

    best = None
    starts = (
        [np.asarray(initial_parameters)]
        if initial_parameters is not None
        else [np.asarray([ceiling0, value, 100.0]) for value in (t500, 0.0, 300.0, 750.0)]
    )
    for start in starts:
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=[(min(0.999, baseline + 0.02), 0.999), (-600, 1_800), (3, 1_000)],
        )
        if best is None or result.fun < best.fun:
            best = result
    assert best is not None
    return best.x, float(best.fun)


def estimate_arrivals(
    errors: np.ndarray,
    onset: int,
    rng: np.random.Generator,
    bootstrap_replicates: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    baseline = errors[onset - 20_000 : onset - 1_000].mean(axis=0)
    first = onset - 100
    last = onset + 600  # includes 1.8 ms after the global onset
    bin_size = 10  # 30 us bins
    segment = errors[first:last]
    n_bins = len(segment) // bin_size
    binned = segment[: n_bins * bin_size].reshape(n_bins, bin_size, -1).sum(axis=1)
    time_us = (np.arange(n_bins) * bin_size + (bin_size - 1) / 2 - 100) * DT_US

    rows = []
    fitted_probabilities = np.empty((n_bins, len(COORDS)))
    for qubit in range(len(COORDS)):
        parameters, nll = fit_qubit_rise(binned[:, qubit], bin_size, time_us, baseline[qubit])
        ceiling, t50, width = parameters
        probability = logistic_probability(time_us, baseline[qubit], ceiling, t50, width)
        fitted_probabilities[:, qubit] = probability
        bootstrap_t50 = []
        for _ in range(bootstrap_replicates):
            simulated = rng.binomial(bin_size, probability)
            simulated_fit, _ = fit_qubit_rise(
                simulated, bin_size, time_us, baseline[qubit], initial_parameters=parameters
            )
            bootstrap_t50.append(simulated_fit[1])
        low, high = np.quantile(bootstrap_t50, [0.025, 0.975])
        sigma = max(15.0, float(np.std(bootstrap_t50, ddof=1)))
        rows.append(
            {
                "qubit": qubit,
                "row": COORDS[qubit, 0],
                "column": COORDS[qubit, 1],
                "baseline": baseline[qubit],
                "ceiling": ceiling,
                "t50_us": t50,
                "t50_ci_low_us": low,
                "t50_ci_high_us": high,
                "t50_sigma_us": sigma,
                "rise_width_us": width,
                "nll": nll,
            }
        )
    return pd.DataFrame(rows), time_us, binned / bin_size


def predict_wavefront(model: str, theta: np.ndarray, coords: np.ndarray) -> np.ndarray:
    row, col = coords[:, 0], coords[:, 1]
    if model == "constant":
        return np.full(len(coords), theta[0])
    if model == "plane":
        t0, gradient_row, gradient_col = theta
        return t0 + gradient_row * row + gradient_col * col
    center_row, center_col, t0, coefficient = theta[:4]
    delta = coords - np.asarray([center_row, center_col])
    if model == "elliptical":
        log_anisotropy, angle = theta[4:]
        cosine, sine = np.cos(angle), np.sin(angle)
        major = cosine * delta[:, 0] + sine * delta[:, 1]
        minor = -sine * delta[:, 0] + cosine * delta[:, 1]
        radius = np.sqrt((major / np.exp(log_anisotropy)) ** 2 + (minor * np.exp(log_anisotropy)) ** 2)
    else:
        radius = np.linalg.norm(delta, axis=1)
    power = theta[4] if model == "power" else (2 if model == "diffusive" else 1)
    return t0 + coefficient * radius**power


def fit_wavefront(
    model: str, coords: np.ndarray, arrival: np.ndarray, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    earliest = coords[np.argmin(arrival)]
    if model == "constant":
        initial = np.asarray([np.average(arrival, weights=1 / np.square(sigma))])
        lower = [-2_000]
        upper = [2_000]
    elif model == "plane":
        initial = np.asarray([np.median(arrival), 0.0, 0.0])
        lower = [-2_000, -1_000, -1_000]
        upper = [2_000, 1_000, 1_000]
    else:
        initial = np.asarray([earliest[0], earliest[1], np.min(arrival), 50.0])
        lower = [-2, -2, -2_000, 0.01]
        upper = [12, 13, 2_000, 2_000]
        if model == "elliptical":
            initial = np.r_[initial, 0.0, 0.0]
            lower += [-1.2, -np.pi]
            upper += [1.2, np.pi]
        elif model == "power":
            initial = np.r_[initial, 1.0]
            lower += [0.25]
            upper += [3.0]

    def residual(theta: np.ndarray) -> np.ndarray:
        return (arrival - predict_wavefront(model, theta, coords)) / sigma

    starts = [initial]
    if model not in ("plane", "constant"):
        for point in coords[np.argsort(arrival)[:5]]:
            trial = initial.copy()
            trial[:2] = point
            starts.append(trial)
    best = min(
        (least_squares(residual, start, bounds=(lower, upper)) for start in starts),
        key=lambda result: np.sum(np.square(result.fun)),
    )
    prediction = predict_wavefront(model, best.x, coords)
    rss = float(np.sum(np.square(arrival - prediction)))
    n, k = len(arrival), len(best.x)
    aic = float(n * np.log(max(rss / n, 1e-12)) + 2 * k)
    return best.x, prediction, rss, aic


def wavefront_comparison(arrivals: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    coords = arrivals[["row", "column"]].to_numpy()
    arrival = arrivals["t50_us"].to_numpy()
    sigma = arrivals["t50_sigma_us"].to_numpy()
    rows = []
    predictions = {}
    for model in ("constant", "circular", "diffusive", "power", "elliptical", "plane"):
        theta, prediction, rss, aic = fit_wavefront(model, coords, arrival, sigma)
        predictions[model] = prediction
        loo_prediction = np.empty(len(arrival))
        for held_out in range(len(arrival)):
            keep = np.arange(len(arrival)) != held_out
            fitted, _, _, _ = fit_wavefront(model, coords[keep], arrival[keep], sigma[keep])
            loo_prediction[held_out] = predict_wavefront(model, fitted, coords[[held_out]])[0]
        row = {
            "model": model,
            "parameters": ";".join(f"{value:.8g}" for value in theta),
            "rss_us2": rss,
            "aic": aic,
            "loo_rmse_us": float(np.sqrt(np.mean(np.square(arrival - loo_prediction)))),
            "loo_mae_us": float(np.mean(np.abs(arrival - loo_prediction))),
        }
        if model not in ("plane", "constant"):
            row.update(
                {
                    "source_row": theta[0],
                    "source_col": theta[1],
                    "t0_us": theta[2],
                    "coefficient": theta[3],
                }
            )
            if model in ("circular", "elliptical"):
                row["apparent_speed_m_per_s"] = 1000 / theta[3]
            if model == "power":
                row["radial_exponent_gamma"] = theta[4]
            if model == "elliptical":
                row["axis_ratio"] = np.exp(2 * abs(theta[4]))
                row["angle_degrees"] = np.degrees(theta[5])
        rows.append(row)
    return pd.DataFrame(rows), predictions


def plot_diagnostics(
    output: Path,
    event: int,
    arrivals: pd.DataFrame,
    time_us: np.ndarray,
    empirical: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    selected = np.argsort(arrivals["t50_us"].to_numpy())[[0, 8, 16, 25]]
    for q in selected:
        row = arrivals.iloc[q]
        axes[0].plot(time_us, empirical[:, q], ".", ms=3, alpha=0.55)
        axes[0].plot(
            time_us,
            logistic_probability(time_us, row.baseline, row.ceiling, row.t50_us, row.rise_width_us),
            lw=1.5,
            label=f"q{q}",
        )
    axes[0].set(xlabel="time from global onset (us)", ylabel="error probability", title="Per-qubit logistic rises")
    axes[0].legend(frameon=False, ncol=2)

    scatter = axes[1].scatter(
        COORDS[:, 1], COORDS[:, 0], c=arrivals["t50_us"], cmap="viridis", s=220,
        marker="s", edgecolor="white", linewidth=0.5,
    )
    axes[1].invert_yaxis()
    axes[1].set_aspect("equal")
    axes[1].set(xlabel="column", ylabel="row", title="Fitted mid-rise time")
    fig.colorbar(scatter, ax=axes[1], label="t50 (us)")

    observed = arrivals["t50_us"].to_numpy()
    for model, prediction in predictions.items():
        axes[2].scatter(observed, prediction, s=24, label=model, alpha=0.8)
    limits = [min(observed.min(), *(x.min() for x in predictions.values())), max(observed.max(), *(x.max() for x in predictions.values()))]
    axes[2].plot(limits, limits, color="black", lw=1, ls="--")
    axes[2].set(xlabel="observed t50 (us)", ylabel="model t50 (us)", title="Wavefront fits")
    axes[2].legend(frameon=False)
    fig.savefig(output / f"wavefront_event_{event}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="extracted/FAST_DATASETS")
    parser.add_argument("--output", default="analysis_results")
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--reuse-arrivals", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260814)

    cached_arrivals = (
        pd.read_csv(output / "qubit_arrival_times.csv")
        if args.reuse_arrivals and (output / "qubit_arrival_times.csv").exists()
        else None
    )
    all_arrivals, all_models, wavefront_bootstrap = [], [], []
    for event, path in enumerate(sorted(Path(args.input).glob("FAST_DATASET_*.csv"))):
        errors = load_fast(path)
        onset, _ = find_event(errors)
        if cached_arrivals is None:
            arrivals, time_us, empirical = estimate_arrivals(errors, onset, rng, args.bootstrap)
            arrivals.insert(0, "event", event)
        else:
            arrivals = cached_arrivals[cached_arrivals["event"] == event].copy()
            first, bin_size = onset - 100, 10
            segment = errors[first : onset + 600]
            n_bins = len(segment) // bin_size
            empirical = segment[: n_bins * bin_size].reshape(n_bins, bin_size, -1).mean(axis=1)
            time_us = (np.arange(n_bins) * bin_size + (bin_size - 1) / 2 - 100) * DT_US
        valid = (
            (arrivals["ceiling"] - arrivals["baseline"] >= 0.15)
            & (arrivals["rise_width_us"] <= 500)
        )
        arrivals["included_in_wavefront"] = valid
        models, predictions_valid = wavefront_comparison(arrivals.loc[valid].reset_index(drop=True))
        predictions = {}
        for model, group in models.groupby("model"):
            theta = np.fromstring(group.iloc[0]["parameters"], sep=";")
            predictions[model] = predict_wavefront(model, theta, COORDS)
        models.insert(0, "event", event)
        all_arrivals.append(arrivals)
        all_models.append(models)
        wavefront_arrivals = arrivals.loc[valid]
        wavefront_coords = wavefront_arrivals[["row", "column"]].to_numpy()
        arrival = wavefront_arrivals["t50_us"].to_numpy()
        sigma = wavefront_arrivals["t50_sigma_us"].to_numpy()
        for replicate in range(200):
            sampled = rng.normal(arrival, sigma)
            theta, _, _, _ = fit_wavefront("circular", wavefront_coords, sampled, sigma)
            wavefront_bootstrap.append(
                {
                    "event": event,
                    "replicate": replicate,
                    "source_row": theta[0],
                    "source_col": theta[1],
                    "t0_us": theta[2],
                    "apparent_speed_m_per_s": 1000 / theta[3],
                }
            )
        plot_diagnostics(output, event, arrivals, time_us, empirical, predictions)

    pd.concat(all_arrivals, ignore_index=True).to_csv(output / "qubit_arrival_times.csv", index=False)
    pd.concat(all_models, ignore_index=True).to_csv(output / "wavefront_model_comparison.csv", index=False)
    pd.DataFrame(wavefront_bootstrap).to_csv(output / "wavefront_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
