#!/usr/bin/env python3
"""Spatial and temporal analysis of the three high-resolution RReCS events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.stats import linregress


# (row, column), in the order given by README.txt. Nearest-neighbour pitch is ~1 mm.
COORDS = np.asarray(
    [
        (2, 7),
        (3, 6), (3, 7), (3, 8), (3, 9),
        (4, 5), (4, 7), (4, 8),
        (5, 4), (5, 5), (5, 6), (5, 7), (5, 8),
        (6, 3), (6, 4), (6, 5), (6, 6), (6, 7),
        (7, 2), (7, 3), (7, 4), (7, 5), (7, 6),
        (8, 3), (8, 4), (8, 5),
    ],
    dtype=float,
)
DT_US = 3.0


def load_fast(path: Path) -> np.ndarray:
    raw = np.loadtxt(path, dtype=np.float32)
    if raw.shape[1] != 29:
        raise ValueError(f"{path} has {raw.shape[1]} columns; expected 29")
    errors = 1.0 - raw[:, 2:-1]
    if errors.shape[1] != len(COORDS):
        raise ValueError("qubit count does not match coordinate table")
    return errors


def find_event(errors: np.ndarray) -> tuple[int, int]:
    total = errors.sum(axis=1)
    peak = int(np.argmax(uniform_filter1d(total, size=100, mode="nearest")))
    lo = max(100, peak - 3_000)
    candidates = np.arange(lo, peak)
    # Change point: next 30 us versus preceding 300 us.
    score = np.asarray(
        [total[t : t + 10].mean() - total[t - 100 : t].mean() for t in candidates]
    )
    onset = int(candidates[np.argmax(score)])
    return onset, peak


def spatial_probability(
    coords: np.ndarray,
    p0: np.ndarray,
    center: np.ndarray,
    amplitude: float,
    scale: float,
    beta: float,
) -> np.ndarray:
    radius = np.linalg.norm(coords - center, axis=1)
    disturbance = amplitude * np.exp(-np.power(radius / scale, beta))
    return np.clip(1.0 - (1.0 - p0) * (1.0 - disturbance), 1e-8, 1 - 1e-8)


def fit_radial(
    counts: np.ndarray,
    n: int,
    p0: np.ndarray,
    *,
    beta_fixed: float | None = None,
    center_fixed: np.ndarray | None = None,
    custom_radius: np.ndarray | None = None,
) -> dict[str, float]:
    excess = np.maximum(counts / n - p0, 0)
    if excess.sum() > 0:
        initial_center = (excess[:, None] * COORDS).sum(axis=0) / excess.sum()
    else:
        initial_center = COORDS.mean(axis=0)

    fit_center = center_fixed is None and custom_radius is None
    fit_beta = beta_fixed is None
    initial = []
    bounds = []
    if fit_center:
        initial += initial_center.tolist()
        bounds += [(0.0, 10.0), (0.0, 11.0)]
    initial += [min(0.95, max(0.05, float(excess.max()))), 2.0]
    bounds += [(1e-4, 0.999), (0.05, 20.0)]
    if fit_beta:
        initial += [1.0]
        bounds += [(0.15, 4.0)]

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        cursor = 0
        if fit_center:
            center = theta[:2]
            cursor = 2
        elif center_fixed is not None:
            center = np.asarray(center_fixed)
        else:
            center = np.asarray([np.nan, np.nan])
        amplitude, scale = theta[cursor : cursor + 2]
        cursor += 2
        beta = float(theta[cursor]) if fit_beta else float(beta_fixed)
        return center, float(amplitude), float(scale), beta

    def objective(theta: np.ndarray) -> float:
        center, amplitude, scale, beta = unpack(theta)
        if custom_radius is None:
            probability = spatial_probability(COORDS, p0, center, amplitude, scale, beta)
        else:
            disturbance = amplitude * np.exp(-np.power(custom_radius / scale, beta))
            probability = np.clip(1 - (1 - p0) * (1 - disturbance), 1e-8, 1 - 1e-8)
        return float(-np.sum(counts * np.log(probability) + (n - counts) * np.log1p(-probability)))

    result = minimize(objective, np.asarray(initial), bounds=bounds, method="L-BFGS-B")
    center, amplitude, scale, beta = unpack(result.x)
    k = len(result.x)
    return {
        "center_row": float(center[0]),
        "center_col": float(center[1]),
        "A": amplitude,
        "lambda_mm": scale,
        "beta": beta,
        "nll": float(result.fun),
        "aic": float(2 * k + 2 * result.fun),
        "converged": bool(result.success),
    }


def loo_centroid_radius(excess: np.ndarray) -> np.ndarray:
    radii = np.empty(len(excess))
    for q in range(len(excess)):
        keep = np.arange(len(excess)) != q
        weights = excess[keep]
        center = (
            (weights[:, None] * COORDS[keep]).sum(axis=0) / weights.sum()
            if weights.sum() > 0
            else COORDS[keep].mean(axis=0)
        )
        radii[q] = np.linalg.norm(COORDS[q] - center)
    return radii


def kernel_loo(excess: np.ndarray) -> tuple[float, float]:
    distances = np.linalg.norm(COORDS[:, None, :] - COORDS[None, :, :], axis=2)
    best = (np.inf, np.nan)
    for bandwidth in np.geomspace(0.2, 10.0, 100):
        weights = np.exp(-np.square(distances / bandwidth))
        np.fill_diagonal(weights, 0)
        prediction = (weights @ excess) / weights.sum(axis=1)
        rmse = float(np.sqrt(np.mean(np.square(prediction - excess))))
        if rmse < best[0]:
            best = (rmse, float(bandwidth))
    return best


def radial_loo(excess: np.ndarray) -> float:
    """Honest leave-one-qubit-out prediction using a separately computed center."""
    predictions = np.empty(len(excess))
    for q in range(len(excess)):
        keep = np.arange(len(excess)) != q
        weights = excess[keep]
        center = (
            (weights[:, None] * COORDS[keep]).sum(axis=0) / weights.sum()
            if weights.sum() > 0
            else COORDS[keep].mean(axis=0)
        )
        radius = np.linalg.norm(COORDS - center, axis=1)

        def loss(theta: np.ndarray) -> float:
            amplitude, scale, beta = theta
            prediction = amplitude * np.exp(-np.power(radius[keep] / scale, beta))
            return float(np.mean(np.square(prediction - excess[keep])))

        fit = minimize(
            loss,
            np.asarray([max(0.05, float(excess[keep].max())), 2.0, 1.0]),
            method="L-BFGS-B",
            bounds=[(0, 1), (0.05, 20), (0.15, 4)],
        )
        amplitude, scale, beta = fit.x
        predictions[q] = amplitude * np.exp(-np.power(radius[q] / scale, beta))
    return float(np.sqrt(np.mean(np.square(predictions - excess))))


def mantel_smoothness(excess: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    spatial = np.linalg.norm(COORDS[:, None, :] - COORDS[None, :, :], axis=2)
    difference = np.abs(excess[:, None] - excess[None, :])
    upper = np.triu_indices(len(excess), 1)
    observed = float(np.corrcoef(spatial[upper], difference[upper])[0, 1])
    permutations = np.empty(2_000)
    for i in range(len(permutations)):
        permuted = rng.permutation(excess)
        diff = np.abs(permuted[:, None] - permuted[None, :])
        permutations[i] = np.corrcoef(spatial[upper], diff[upper])[0, 1]
    p_value = float((1 + np.count_nonzero(permutations >= observed)) / (1 + len(permutations)))
    return observed, p_value


def wavefront_estimates(
    errors: np.ndarray,
    p0: np.ndarray,
    onset: int,
    center: np.ndarray,
) -> list[dict[str, float]]:
    smoothed_excess = uniform_filter1d(errors, size=20, axis=0, mode="nearest") - p0
    radius = np.linalg.norm(COORDS - center, axis=1)
    rows = []
    for threshold in (0.15, 0.25, 0.35):
        crossing = np.full(len(COORDS), np.nan)
        for q in range(len(COORDS)):
            candidates = np.flatnonzero(smoothed_excess[onset : onset + 600, q] > threshold)
            if len(candidates):
                crossing[q] = candidates[0] * DT_US
        valid = np.isfinite(crossing)
        regression = linregress(radius[valid], crossing[valid])
        rows.append(
            {
                "threshold": threshold,
                "qubits_crossing": int(valid.sum()),
                "slope_us_per_mm": float(regression.slope),
                "apparent_speed_m_per_s": float(1000 / regression.slope) if regression.slope > 0 else np.nan,
                "r_value": float(regression.rvalue),
                "p_value": float(regression.pvalue),
            }
        )
    return rows


def plot_event(
    output: Path,
    name: str,
    errors: np.ndarray,
    p0: np.ndarray,
    onset: int,
    peak: int,
) -> None:
    total = errors.sum(axis=1)
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), constrained_layout=True)
    lo = max(0, onset - 1_000)
    hi = min(len(total), onset + 12_000)
    time_ms = (np.arange(lo, hi) - onset) * DT_US / 1000
    axes[0].plot(time_ms, uniform_filter1d(total[lo:hi], 30), lw=1)
    axes[0].axvline(0, color="black", ls="--", lw=0.8)
    axes[0].axvline((peak - onset) * DT_US / 1000, color="tab:red", ls=":", lw=0.8)
    axes[0].set(xlabel="time from onset (ms)", ylabel="simultaneous errors", title=name)

    windows = [(-400, -100), (0, 300), (1_200, 1_500), (10_000, 10_300)]
    labels = ["baseline", "0–0.3 ms", "1.2–1.5 ms", "10–10.3 ms"]
    image = None
    for axis, (start_us, end_us), label in zip(axes[1:], windows, labels):
        start = onset + int(round(start_us / DT_US))
        end = onset + int(round(end_us / DT_US))
        probability = errors[max(0, start) : min(len(errors), end)].mean(axis=0)
        image = axis.scatter(
            COORDS[:, 1], COORDS[:, 0], c=probability, marker="s", s=240,
            vmin=0, vmax=1, cmap="inferno", edgecolor="white", linewidth=0.4,
        )
        axis.invert_yaxis()
        axis.set_aspect("equal")
        axis.set(title=label, xlabel="column")
        axis.set_xticks(range(2, 10))
        axis.set_yticks(range(2, 9))
    assert image is not None
    fig.colorbar(image, ax=axes[1:], label="error probability", shrink=0.85)
    fig.savefig(output / f"{name}_spacetime.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="extracted/FAST_DATASETS")
    parser.add_argument("--output", default="analysis_results")
    args = parser.parse_args()
    input_dir, output = Path(args.input), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260814)

    event_rows, model_rows, parameter_rows, wavefront_rows = [], [], [], []
    for event_number, path in enumerate(sorted(input_dir.glob("FAST_DATASET_*.csv"))):
        errors = load_fast(path)
        onset, peak = find_event(errors)
        base_start, base_end = max(0, onset - 20_000), max(1, onset - 1_000)
        p0 = errors[base_start:base_end].mean(axis=0)
        early = errors[onset : onset + 100]
        counts = early.sum(axis=0)
        excess = np.maximum(early.mean(axis=0) - p0, 0)
        centroid = (excess[:, None] * COORDS).sum(axis=0) / excess.sum()
        covariance = np.cov(COORDS.T, aweights=np.maximum(excess, 1e-9))
        eigenvalues = np.linalg.eigvalsh(covariance)

        fits = {
            "joint_stretched": fit_radial(counts, len(early), p0),
            "centroid_stretched": fit_radial(counts, len(early), p0, center_fixed=centroid),
            "centroid_exponential": fit_radial(counts, len(early), p0, beta_fixed=1, center_fixed=centroid),
            "centroid_gaussian": fit_radial(counts, len(early), p0, beta_fixed=2, center_fixed=centroid),
            "loo_centroid_stretched": fit_radial(
                counts, len(early), p0, custom_radius=loo_centroid_radius(excess)
            ),
        }
        for method, fit in fits.items():
            model_rows.append({"event": event_number, "method": method, **fit})

        kernel_rmse, bandwidth = kernel_loo(excess)
        radial_rmse = radial_loo(excess)
        mantel_r, mantel_p = mantel_smoothness(excess, rng)
        total = errors.sum(axis=1)
        event_rows.append(
            {
                "event": event_number,
                "file": path.name,
                "onset_cycle": onset,
                "onset_time_ms": onset * DT_US / 1000,
                "peak_cycle_smoothed": peak,
                "rise_to_peak_ms": (peak - onset) * DT_US / 1000,
                "baseline_errors": float(total[base_start:base_end].mean()),
                "peak_errors_300us": float(uniform_filter1d(total, 100)[peak]),
                "centroid_row": float(centroid[0]),
                "centroid_col": float(centroid[1]),
                "anisotropy_ratio": float(np.sqrt(eigenvalues[-1] / eigenvalues[0])),
                "centroid_free_kernel_rmse": kernel_rmse,
                "centroid_free_bandwidth_mm": bandwidth,
                "loo_radial_rmse": radial_rmse,
                "mantel_r": mantel_r,
                "mantel_permutation_p": mantel_p,
            }
        )

        source = np.asarray([fits["joint_stretched"]["center_row"], fits["joint_stretched"]["center_col"]])
        for row in wavefront_estimates(errors, p0, onset, source):
            wavefront_rows.append({"event": event_number, **row})

        windows = [(start, start + 300) for start in range(0, 3_000, 300)]
        windows += [(3_000, 5_000), (5_000, 10_000), (10_000, 20_000)]
        for start_us, end_us in windows:
            start = onset + int(round(start_us / DT_US))
            end = onset + int(round(end_us / DT_US))
            sample = errors[start:end]
            fit = fit_radial(sample.sum(axis=0), len(sample), p0, center_fixed=source)
            exponential = fit_radial(
                sample.sum(axis=0), len(sample), p0, beta_fixed=1, center_fixed=source
            )
            gaussian = fit_radial(
                sample.sum(axis=0), len(sample), p0, beta_fixed=2, center_fixed=source
            )
            probability = spatial_probability(
                COORDS, p0, source, fit["A"], fit["lambda_mm"], fit["beta"]
            )
            bootstrap = []
            for _ in range(100):
                simulated = rng.binomial(len(sample), probability)
                bootstrap.append(
                    fit_radial(simulated, len(sample), p0, center_fixed=source)
                )
            disturbance = np.maximum(sample.mean(axis=0) - p0, 0)
            radius = np.linalg.norm(COORDS - source, axis=1)
            effective_radius = float(
                np.sqrt(np.sum(disturbance * radius**2) / np.sum(disturbance))
            )
            parameter_rows.append(
                {
                    "event": event_number,
                    "start_ms": start_us / 1000,
                    "end_ms": end_us / 1000,
                    "midpoint_ms": (start_us + end_us) / 2000,
                    "effective_radius_mm": effective_radius,
                    "A_ci_low": float(np.quantile([row["A"] for row in bootstrap], 0.025)),
                    "A_ci_high": float(np.quantile([row["A"] for row in bootstrap], 0.975)),
                    "lambda_ci_low": float(np.quantile([row["lambda_mm"] for row in bootstrap], 0.025)),
                    "lambda_ci_high": float(np.quantile([row["lambda_mm"] for row in bootstrap], 0.975)),
                    "beta_ci_low": float(np.quantile([row["beta"] for row in bootstrap], 0.025)),
                    "beta_ci_high": float(np.quantile([row["beta"] for row in bootstrap], 0.975)),
                    "delta_aic_exponential_minus_stretched": exponential["aic"] - fit["aic"],
                    "delta_aic_gaussian_minus_stretched": gaussian["aic"] - fit["aic"],
                    **fit,
                }
            )
        plot_event(output, f"fast_event_{event_number}", errors, p0, onset, peak)

    pd.DataFrame(event_rows).to_csv(output / "fast_event_summary.csv", index=False)
    pd.DataFrame(model_rows).to_csv(output / "spatial_model_comparison.csv", index=False)
    parameters = pd.DataFrame(parameter_rows)
    parameters.to_csv(output / "stretched_parameters_over_time.csv", index=False)
    pd.DataFrame(wavefront_rows).to_csv(output / "wavefront_speed_sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5), constrained_layout=True)
    columns = ["A", "lambda_mm", "beta", "effective_radius_mm"]
    labels = ["A", "lambda (mm)", "beta", "effective radius (mm)"]
    for event, group in parameters.groupby("event"):
        for axis, column, label in zip(axes, columns, labels):
            axis.plot(group["midpoint_ms"], group[column], marker="o", ms=3, label=f"event {event}")
            axis.set(xlabel="time from onset (ms)", ylabel=label)
    axes[0].legend(frameon=False)
    fig.savefig(output / "stretched_parameters_over_time.png", dpi=180)
    plt.close(fig)

    metadata = {
        "dt_us": DT_US,
        "qubit_count": len(COORDS),
        "baseline_window": "20 ms to 3 ms before detected onset",
        "early_spatial_window": "0 to 300 us after detected onset",
        "probability_model": "p=p0+(1-p0)*A*exp(-(r/lambda)^beta)",
        "important_limit": "threshold-crossing speed is an apparent hotspot expansion speed, not a direct phonon group velocity",
    }
    (output / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
