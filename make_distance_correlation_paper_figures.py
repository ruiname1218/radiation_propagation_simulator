#!/usr/bin/env python3
"""Generate publication-ready figures for distance-dependent error correlation.

The script consumes the tabular outputs of ``analyze_distance_correlation.py``.
It does not refit or alter the simulator.  Every figure is exported as PDF and
SVG (vector) and as a 600-dpi PNG.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_distance_correlation import WINDOWS_MS, curve_value


SOURCE = Path("distance_correlation_analysis")
OUTPUT = SOURCE / "paper_figures"

# Okabe--Ito colorblind-safe palette.
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
BLACK = "#202124"
GREY = "#777777"
LIGHT_GREY = "#D9D9D9"

WINDOW_ORDER = [
    "onset_0_0.5",
    "early_0.5_1.5",
    "mid_1.5_3",
    "recovery_3_5",
    "late_5_10",
]
WINDOW_LABELS = {
    "onset_0_0.5": "0–0.5 ms",
    "early_0.5_1.5": "0.5–1.5 ms",
    "mid_1.5_3": "1.5–3 ms",
    "recovery_3_5": "3–5 ms",
    "late_5_10": "5–10 ms",
    "post_0_10": "0–10 ms",
}
WINDOW_COLORS = {
    "onset_0_0.5": VERMILLION,
    "early_0.5_1.5": ORANGE,
    "mid_1.5_3": GREEN,
    "recovery_3_5": SKY,
    "late_5_10": BLUE,
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.linewidth": 0.7,
            "axes.edgecolor": BLACK,
            "axes.labelcolor": BLACK,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.5,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.55, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.16,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (
        ("pdf", {}),
        ("svg", {}),
        ("png", {"dpi": 600}),
    ):
        fig.savefig(OUTPUT / f"{stem}.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def subset_curve(correlations: pd.DataFrame, split: str, window: str) -> pd.DataFrame:
    return correlations[
        correlations.split.eq(split) & correlations.window.eq(window)
    ].sort_values("distance_bin")


def gaussian_fit_row(fits: pd.DataFrame, split: str, window: str) -> pd.Series:
    return fits[
        fits.split.eq(split) & fits.window.eq(window) & fits.model.eq("gaussian")
    ].iloc[0]


def theta_from_row(row: pd.Series) -> np.ndarray:
    return np.asarray(
        [row.offset, row.amplitude, row.correlation_length_mm, row.alpha],
        dtype=float,
    )


def asymmetric_yerr(curve: pd.DataFrame) -> np.ndarray:
    y = curve.pearson_correlation.to_numpy()
    return np.vstack(
        [
            y - curve.correlation_ci_low.to_numpy(),
            curve.correlation_ci_high.to_numpy() - y,
        ]
    )


def asymmetric_xerr(curve: pd.DataFrame) -> np.ndarray:
    x = curve.distance_mean_mm.to_numpy()
    return np.vstack(
        [
            x - curve.distance_low_mm.to_numpy(),
            curve.distance_high_mm.to_numpy() - x,
        ]
    )


def plot_empirical_points(
    ax: plt.Axes,
    curve: pd.DataFrame,
    color: str,
    label: str | None = None,
    marker: str = "o",
    include_xerr: bool = False,
) -> None:
    ax.errorbar(
        curve.distance_mean_mm,
        curve.pearson_correlation,
        yerr=asymmetric_yerr(curve),
        xerr=asymmetric_xerr(curve) if include_xerr else None,
        fmt=marker,
        color=color,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.45,
        elinewidth=0.8,
        capsize=2,
        label=label,
        zorder=4,
    )


def make_figure_1(correlations: pd.DataFrame, fits: pd.DataFrame, report: dict) -> None:
    """Primary empirical distance-dependence figure with fit residuals."""
    curve = subset_curve(correlations, "calibration", "post_0_10")
    fit = gaussian_fit_row(fits, "calibration", "post_0_10")
    theta = theta_from_row(fit)
    dense_x = np.linspace(0.75, 6.2, 400)
    prediction = curve_value("gaussian", curve.distance_mean_mm.to_numpy(), theta)
    residual = curve.pearson_correlation.to_numpy() - prediction

    fig = plt.figure(figsize=(3.45, 4.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.04)
    ax = fig.add_subplot(grid[0])
    ax_r = fig.add_subplot(grid[1], sharex=ax)

    plot_empirical_points(ax, curve, BLUE, "Observed")
    ax.fill_between(
        curve.distance_mean_mm,
        curve.correlation_ci_low,
        curve.correlation_ci_high,
        color=BLUE,
        alpha=0.12,
        linewidth=0,
        label="95% recording-bootstrap CI",
        zorder=1,
    )
    ax.plot(
        dense_x,
        curve_value("gaussian", dense_x, theta),
        color=VERMILLION,
        label="Gaussian model",
        zorder=3,
    )
    ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    ax.set_ylim(0.045, 0.145)
    ax.legend(loc="upper right")
    clean_axis(ax)
    ax.tick_params(labelbottom=False)
    ax.text(
        0.04,
        0.07,
        rf"$\rho(d)={fit.offset:.3f}+{fit.amplitude:.3f}\exp[-\frac{{1}}{{2}}(d/{fit.correlation_length_mm:.2f})^2]$"
        + "\n"
        + rf"$N={report['calibration_events']}$ events; "
        + rf"$R={report['calibration_recordings']}$ recordings",
        transform=ax.transAxes,
        fontsize=7.4,
        va="bottom",
    )

    ax_r.axhline(0, color=GREY, linewidth=0.8, linestyle="--")
    ax_r.errorbar(
        curve.distance_mean_mm,
        residual,
        yerr=asymmetric_yerr(curve),
        fmt="o",
        color=BLUE,
        markeredgecolor="white",
        markeredgewidth=0.45,
        elinewidth=0.8,
        capsize=2,
    )
    ax_r.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax_r.set_ylabel("Residual")
    ax_r.set_xlim(0.7, 6.25)
    ax_r.set_ylim(-0.025, 0.025)
    clean_axis(ax_r)
    panel_label(ax, "a")
    panel_label(ax_r, "b")
    save_all(fig, "fig1_empirical_distance_dependence")


def make_figure_2(cv: pd.DataFrame, selection: pd.DataFrame) -> None:
    """Recording-group cross-validation and one-SE model selection."""
    order = ["constant", "exponential", "gaussian", "stretched"]
    fold_scores = (
        cv.groupby(["fold", "model"], as_index=False).heldout_rmse.mean()
    )
    summary = selection.set_index("model").loc[order]
    best = selection.loc[selection.mean_heldout_rmse.idxmin()]
    threshold = float(best.mean_heldout_rmse + best.rmse_se)

    fig, ax = plt.subplots(figsize=(3.45, 3.0), constrained_layout=True)
    for index, model in enumerate(order):
        values = fold_scores.loc[fold_scores.model.eq(model), "heldout_rmse"].to_numpy()
        jitter = np.linspace(-0.10, 0.10, len(values))
        color = VERMILLION if model == "gaussian" else GREY
        ax.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=17,
            color=color,
            alpha=0.68,
            linewidth=0,
            zorder=2,
        )
        row = summary.loc[model]
        ax.errorbar(
            index,
            row.mean_heldout_rmse,
            yerr=row.rmse_se,
            fmt="D",
            markersize=5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
            elinewidth=1.1,
            capsize=3,
            zorder=4,
        )
    ax.axhline(
        threshold,
        color=BLACK,
        linestyle="--",
        linewidth=0.9,
        label="One-SE threshold",
        zorder=1,
    )
    ax.set_xticks(np.arange(len(order)), ["Constant", "Exponential", "Gaussian", "Stretched"])
    ax.tick_params(axis="x", rotation=22)
    ax.set_ylabel("Held-out RMSE")
    ax.set_ylim(0.0, max(0.055, fold_scores.heldout_rmse.max() * 1.12))
    ax.legend(loc="upper right")
    ax.text(
        0.03,
        0.95,
        "Points: held-out recording folds\nDiamonds: mean ± SE",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
    )
    ax.text(
        2,
        summary.loc["gaussian", "mean_heldout_rmse"] + 0.006,
        "selected",
        color=VERMILLION,
        ha="center",
        fontsize=7.5,
        fontweight="bold",
    )
    clean_axis(ax)
    save_all(fig, "fig2_recording_group_model_selection")


def ci_triplet(intervals: pd.DataFrame, split: str, window: str, parameter: str) -> tuple[float, float, float]:
    rows = intervals[
        intervals.split.eq(split) & intervals.window.eq(window)
    ].sort_values("level_2")
    indexed = rows.set_index("level_2")[parameter]
    return float(indexed.loc[0.025]), float(indexed.loc[0.5]), float(indexed.loc[0.975])


def make_figure_3(fits: pd.DataFrame, intervals: pd.DataFrame) -> None:
    """Time evolution of the fitted Gaussian parameters."""
    mids = np.asarray([np.mean(WINDOWS_MS[w]) for w in WINDOW_ORDER])
    half_widths = np.asarray([(WINDOWS_MS[w][1] - WINDOWS_MS[w][0]) / 2 for w in WINDOW_ORDER])
    specs = [
        ("offset", r"Long-range offset, $b$", BLUE, (0.0, 0.10)),
        ("amplitude", r"Local amplitude, $A$", VERMILLION, (0.0, 0.15)),
        ("correlation_length_mm", r"Correlation length, $L$ (mm)", GREEN, (1.5, 5.0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True, sharex=True)
    for label, (ax, (parameter, ylabel, color, ylim)) in zip("abc", zip(axes, specs)):
        point = []
        low = []
        high = []
        for window in WINDOW_ORDER:
            row = gaussian_fit_row(fits, "calibration", window)
            point.append(float(row[parameter]))
            ci_low, _, ci_high = ci_triplet(intervals, "calibration", window, parameter)
            low.append(ci_low)
            high.append(ci_high)
        point = np.asarray(point)
        yerr = np.vstack([point - np.asarray(low), np.asarray(high) - point])
        ax.errorbar(
            mids,
            point,
            xerr=half_widths,
            yerr=yerr,
            fmt="o-",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            capsize=2,
            elinewidth=0.9,
        )
        ax.set_xlabel("Time after onset (ms)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.15, 10.15)
        ax.set_ylim(*ylim)
        clean_axis(ax)
        panel_label(ax, label)
    fig.text(
        0.5,
        -0.02,
        "Error bars: 95% source-recording bootstrap intervals; horizontal bars: fitted time windows.",
        ha="center",
        fontsize=7.5,
        color=GREY,
    )
    save_all(fig, "fig3_temporal_parameter_evolution")


def make_figure_4(
    correlations: pd.DataFrame,
    fits: pd.DataFrame,
    heldout: pd.DataFrame,
) -> None:
    """Calibration-frozen Gaussian prediction on validation and test recordings."""
    calibration_fit = gaussian_fit_row(fits, "calibration", "post_0_10")
    theta = theta_from_row(calibration_fit)
    dense_x = np.linspace(0.75, 6.2, 400)
    fixed_prediction = curve_value("gaussian", dense_x, theta)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True, sharey=True)
    for label, ax, split, color in zip("ab", axes, ["validation", "test"], [ORANGE, GREEN]):
        curve = subset_curve(correlations, split, "post_0_10")
        plot_empirical_points(ax, curve, color, f"{split.capitalize()} data")
        ax.fill_between(
            curve.distance_mean_mm,
            curve.correlation_ci_low,
            curve.correlation_ci_high,
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        ax.plot(dense_x, fixed_prediction, color=BLACK, linestyle="--", label="Calibration-frozen model")
        rmse = float(
            heldout[
                heldout.evaluation_split.eq(split) & heldout.window.eq("post_0_10")
            ].iloc[0].weighted_rmse
        )
        ax.text(
            0.96,
            0.08,
            f"weighted RMSE = {rmse:.4f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
        )
        ax.set_xlabel("Qubit-pair distance, $d$ (mm)")
        ax.set_xlim(0.7, 6.25)
        # The held-out recording-bootstrap intervals are substantially wider
        # than calibration intervals; retain their full range rather than
        # visually clipping the uncertainty.
        ax.set_ylim(0.025, 0.18)
        ax.legend(loc="upper right")
        clean_axis(ax)
        panel_label(ax, label)
    axes[0].set_ylabel(r"Binary-error correlation, $\rho(d)$")
    save_all(fig, "fig4_calibration_frozen_heldout_evaluation")


def make_figure_5(
    correlations: pd.DataFrame,
    simulation: pd.DataFrame,
    fits: pd.DataFrame,
) -> None:
    """Direct real-versus-simulation curve comparison and distance residual."""
    real = subset_curve(correlations, "calibration", "post_0_10")
    simulated = simulation[simulation.window.eq("post_0_10")].sort_values("distance_bin")
    real_fit = gaussian_fit_row(fits, "calibration", "post_0_10")
    sim_fit = gaussian_fit_row(fits, "v5_simulation", "post_0_10")
    dense_x = np.linspace(0.75, 6.2, 400)
    residual = simulated.pearson_correlation.to_numpy() - real.pearson_correlation.to_numpy()
    weights = np.sqrt(real.pair_count.to_numpy())
    rmse = float(np.sqrt(np.average(np.square(residual), weights=weights)))

    fig = plt.figure(figsize=(3.45, 4.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.04)
    ax = fig.add_subplot(grid[0])
    ax_r = fig.add_subplot(grid[1], sharex=ax)
    plot_empirical_points(ax, real, BLUE, "Google MAIN")
    ax.fill_between(
        real.distance_mean_mm,
        real.correlation_ci_low,
        real.correlation_ci_high,
        color=BLUE,
        alpha=0.12,
        linewidth=0,
    )
    ax.plot(
        simulated.distance_mean_mm,
        simulated.pearson_correlation,
        "s",
        color=BLACK,
        markerfacecolor="white",
        markeredgewidth=1.0,
        label="v5 simulation",
        zorder=4,
    )
    ax.plot(dense_x, curve_value("gaussian", dense_x, theta_from_row(real_fit)), color=BLUE)
    ax.plot(
        dense_x,
        curve_value("gaussian", dense_x, theta_from_row(sim_fit)),
        color=BLACK,
        linestyle="--",
    )
    ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    ax.set_ylim(0.045, 0.13)
    ax.legend(loc="upper right")
    ax.text(
        0.04,
        0.07,
        rf"$L_{{real}}={real_fit.correlation_length_mm:.2f}$ mm; "
        + rf"$L_{{sim}}={sim_fit.correlation_length_mm:.2f}$ mm"
        + "\n"
        + f"weighted curve RMSE = {rmse:.4f}",
        transform=ax.transAxes,
        fontsize=7.5,
        va="bottom",
    )
    clean_axis(ax)
    ax.tick_params(labelbottom=False)

    ax_r.axhline(0, color=GREY, linewidth=0.8, linestyle="--")
    ax_r.plot(real.distance_mean_mm, residual, "s-", color=BLACK, markerfacecolor="white")
    ax_r.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax_r.set_ylabel("Sim. − real")
    ax_r.set_xlim(0.7, 6.25)
    ax_r.set_ylim(-0.015, 0.02)
    clean_axis(ax_r)
    panel_label(ax, "a")
    panel_label(ax_r, "b")
    save_all(fig, "fig5_real_vs_simulation_distance_correlation")


def make_figure_6(simulation_rmse: pd.DataFrame) -> None:
    """Simulation-to-real mismatch across time windows and data splits."""
    fig, ax = plt.subplots(figsize=(7.2, 2.8), constrained_layout=True)
    x = np.arange(len(WINDOW_ORDER))
    split_specs = [
        ("calibration", BLUE, "o"),
        ("validation", ORANGE, "s"),
        ("test", GREEN, "^"),
    ]
    for split, color, marker in split_specs:
        rows = simulation_rmse[simulation_rmse.real_split.eq(split)].set_index("window")
        values = np.asarray([rows.loc[w, "weighted_rmse"] for w in WINDOW_ORDER])
        ax.plot(x, values, marker=marker, color=color, label=split.capitalize())
    ax.set_xticks(x, [WINDOW_LABELS[w] for w in WINDOW_ORDER])
    ax.set_xlabel("Time window after onset")
    ax.set_ylabel("Simulation-to-real weighted RMSE")
    ax.set_ylim(bottom=0)
    ax.legend(ncol=3, loc="upper center")
    clean_axis(ax)
    pooled = simulation_rmse[simulation_rmse.window.eq("post_0_10")].set_index("real_split")
    ax.text(
        0.99,
        0.94,
        "Pooled 0–10 ms RMSE\n"
        + "  ".join(f"{s[:3]}. {pooled.loc[s, 'weighted_rmse']:.4f}" for s in ["calibration", "validation", "test"]),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": LIGHT_GREY},
    )
    save_all(fig, "fig6_simulation_mismatch_by_time")


def candidate_model_style(model: str) -> tuple[str, str, str]:
    styles = {
        "constant": (GREY, ":", "Constant"),
        "exponential": (ORANGE, "-.", "Exponential"),
        "gaussian": (VERMILLION, "-", "Gaussian"),
        "stretched": (PURPLE, "--", "Stretched exponential"),
    }
    return styles[model]


def candidate_theta(row: pd.Series) -> np.ndarray:
    if row.name == "constant":
        return np.asarray([row.offset], dtype=float)
    return theta_from_row(row)


def make_figure_7(
    correlations: pd.DataFrame,
    fits: pd.DataFrame,
) -> None:
    """Overlay all candidate distance laws and compare their residuals."""
    curve = subset_curve(correlations, "calibration", "post_0_10")
    candidates = fits[
        fits.split.eq("calibration") & fits.window.eq("post_0_10")
    ].set_index("model")
    dense_x = np.linspace(0.75, 6.2, 400)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    ax, ax_r = axes
    plot_empirical_points(ax, curve, BLUE, "Observed")
    ax.fill_between(
        curve.distance_mean_mm,
        curve.correlation_ci_low,
        curve.correlation_ci_high,
        color=BLUE,
        alpha=0.10,
        linewidth=0,
        zorder=1,
    )
    for model in ["constant", "exponential", "gaussian", "stretched"]:
        row = candidates.loc[model]
        color, linestyle, label = candidate_model_style(model)
        ax.plot(
            dense_x,
            curve_value(model, dense_x, candidate_theta(row)),
            color=color,
            linestyle=linestyle,
            label=label,
            zorder=3,
        )
        prediction = curve_value(
            model,
            curve.distance_mean_mm.to_numpy(),
            candidate_theta(row),
        )
        residual = curve.pearson_correlation.to_numpy() - prediction
        ax_r.plot(
            curve.distance_mean_mm,
            residual,
            marker="o",
            color=color,
            linestyle=linestyle,
            label=label,
        )
    ax.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    ax.set_xlim(0.7, 6.25)
    ax.set_ylim(0.045, 0.145)
    ax.legend(loc="upper right", fontsize=7)
    clean_axis(ax)
    panel_label(ax, "a")

    ax_r.axhline(0, color=BLACK, linewidth=0.8, linestyle=":")
    ax_r.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax_r.set_ylabel("Observed − fitted correlation")
    ax_r.set_xlim(0.7, 6.25)
    ax_r.set_ylim(-0.035, 0.035)
    clean_axis(ax_r)
    panel_label(ax_r, "b")
    save_all(fig, "fig7_candidate_distance_law_comparison")


def make_figure_s2(
    correlations: pd.DataFrame,
    fits: pd.DataFrame,
    selection: pd.DataFrame,
) -> None:
    """One panel per candidate model, including fit and CV error."""
    curve = subset_curve(correlations, "calibration", "post_0_10")
    candidates = fits[
        fits.split.eq("calibration") & fits.window.eq("post_0_10")
    ].set_index("model")
    cv_summary = selection.set_index("model")
    dense_x = np.linspace(0.75, 6.2, 400)
    models = ["constant", "exponential", "gaussian", "stretched"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True, sharex=True, sharey=True)
    for label, ax, model in zip("abcd", axes.flat, models):
        row = candidates.loc[model]
        cv = cv_summary.loc[model]
        color, linestyle, display_name = candidate_model_style(model)
        plot_empirical_points(ax, curve, BLUE)
        ax.fill_between(
            curve.distance_mean_mm,
            curve.correlation_ci_low,
            curve.correlation_ci_high,
            color=BLUE,
            alpha=0.10,
            linewidth=0,
        )
        ax.plot(
            dense_x,
            curve_value(model, dense_x, candidate_theta(row)),
            color=color,
            linestyle=linestyle,
        )
        if model == "constant":
            parameters = rf"$b={row.offset:.3f}$"
        elif model == "stretched":
            parameters = (
                rf"$b={row.offset:.3f}$, $A={row.amplitude:.3f}$" + "\n"
                + rf"$L={row.correlation_length_mm:.2f}$ mm, $\alpha={row.alpha:.2f}$"
            )
        else:
            parameters = (
                rf"$b={row.offset:.3f}$, $A={row.amplitude:.3f}$" + "\n"
                + rf"$L={row.correlation_length_mm:.2f}$ mm"
            )
        note = (
            parameters
            + "\n"
            + f"fit RMSE = {row.weighted_rmse:.4f}"
            + "\n"
            + f"CV RMSE = {cv.mean_heldout_rmse:.4f} ± {cv.rmse_se:.4f}"
        )
        if model == "exponential" and np.isclose(row.correlation_length_mm, 50.0, atol=1e-3):
            note += "\n$L$ reached fit bound"
        ax.text(0.04, 0.07, note, transform=ax.transAxes, va="bottom", fontsize=7.2)
        title = display_name + (" (selected)" if bool(cv.selected_by_one_se_rule) else "")
        ax.set_title(title, color=color if model == "gaussian" else BLACK, pad=3)
        ax.set_xlim(0.7, 6.25)
        ax.set_ylim(0.045, 0.145)
        clean_axis(ax)
        panel_label(ax, label)
    for ax in axes[-1, :]:
        ax.set_xlabel("Qubit-pair distance, $d$ (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    save_all(fig, "figS2_candidate_model_small_multiples")


def make_figure_s1(correlations: pd.DataFrame, fits: pd.DataFrame) -> None:
    """Supplementary small multiples for all post-onset windows."""
    windows = WINDOW_ORDER + ["post_0_10"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), constrained_layout=True, sharex=True, sharey=True)
    dense_x = np.linspace(0.75, 6.2, 400)
    for label, ax, window in zip("abcdef", axes.flat, windows):
        curve = subset_curve(correlations, "calibration", window)
        fit = gaussian_fit_row(fits, "calibration", window)
        color = WINDOW_COLORS.get(window, PURPLE)
        plot_empirical_points(ax, curve, color)
        ax.fill_between(
            curve.distance_mean_mm,
            curve.correlation_ci_low,
            curve.correlation_ci_high,
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        ax.plot(dense_x, curve_value("gaussian", dense_x, theta_from_row(fit)), color=BLACK, linestyle="--")
        ax.set_title(WINDOW_LABELS[window], pad=3)
        ax.text(
            0.95,
            0.92,
            rf"$A={fit.amplitude:.3f}$" + "\n" + rf"$L={fit.correlation_length_mm:.2f}$ mm",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
        )
        clean_axis(ax)
        panel_label(ax, label)
    for ax in axes[-1, :]:
        ax.set_xlabel("Qubit-pair distance (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    axes[0, 0].set_xlim(0.7, 6.25)
    axes[0, 0].set_ylim(0.02, 0.18)
    save_all(fig, "figS1_time_resolved_distance_dependence")


def make_tables(
    fits: pd.DataFrame,
    intervals: pd.DataFrame,
    heldout: pd.DataFrame,
    simulation_rmse: pd.DataFrame,
    selection: pd.DataFrame,
) -> None:
    parameter_rows = []
    for window in WINDOW_ORDER + ["post_0_10"]:
        fit = gaussian_fit_row(fits, "calibration", window)
        row: dict[str, float | str] = {
            "window_ms": WINDOW_LABELS[window].replace(" ms", ""),
            "offset_b": float(fit.offset),
            "local_amplitude_A": float(fit.amplitude),
            "correlation_length_L_mm": float(fit.correlation_length_mm),
            "calibration_weighted_rmse": float(fit.weighted_rmse),
        }
        for parameter, output_name in [
            ("offset", "offset_b"),
            ("amplitude", "local_amplitude_A"),
            ("correlation_length_mm", "correlation_length_L_mm"),
        ]:
            low, _, high = ci_triplet(intervals, "calibration", window, parameter)
            row[f"{output_name}_ci_low"] = low
            row[f"{output_name}_ci_high"] = high
        parameter_rows.append(row)
    pd.DataFrame(parameter_rows).to_csv(OUTPUT / "table1_gaussian_parameters.csv", index=False)

    validation_rows = []
    calibration_fit = gaussian_fit_row(fits, "calibration", "post_0_10")
    for split in ["calibration", "validation", "test"]:
        if split == "calibration":
            frozen_rmse = float(calibration_fit.weighted_rmse)
        else:
            frozen_rmse = float(
                heldout[
                    heldout.evaluation_split.eq(split) & heldout.window.eq("post_0_10")
                ].iloc[0].weighted_rmse
            )
        sim_rmse = float(
            simulation_rmse[
                simulation_rmse.real_split.eq(split) & simulation_rmse.window.eq("post_0_10")
            ].iloc[0].weighted_rmse
        )
        validation_rows.append(
            {
                "real_data_split": split,
                "calibration_frozen_gaussian_rmse": frozen_rmse,
                "v5_simulation_curve_rmse": sim_rmse,
            }
        )
    pd.DataFrame(validation_rows).to_csv(OUTPUT / "table2_validation_summary.csv", index=False)

    formulas = {
        "constant": "rho(d) = b",
        "exponential": "rho(d) = b + A exp(-d/L)",
        "gaussian": "rho(d) = b + A exp[-0.5(d/L)^2]",
        "stretched": "rho(d) = b + A exp[-(d/L)^alpha]",
    }
    post_fits = fits[
        fits.split.eq("calibration") & fits.window.eq("post_0_10")
    ].set_index("model")
    cv_summary = selection.set_index("model")
    comparison_rows = []
    for model in ["constant", "exponential", "gaussian", "stretched"]:
        fit = post_fits.loc[model]
        cv = cv_summary.loc[model]
        warning = ""
        if model == "exponential" and np.isclose(fit.correlation_length_mm, 50.0, atol=1e-3):
            warning = "L reached the 50-mm upper fit bound; parameters are weakly identified"
        elif model == "gaussian":
            warning = "selected by the one-SE rule"
        elif model == "stretched":
            warning = "lowest mean CV RMSE, but adds a free alpha parameter"
        comparison_rows.append(
            {
                "model": model,
                "formula": formulas[model],
                "offset_b": fit.offset,
                "amplitude_A": fit.amplitude,
                "correlation_length_L_mm": fit.correlation_length_mm,
                "alpha": fit.alpha,
                "post_0_10_calibration_fit_rmse": fit.weighted_rmse,
                "recording_group_cv_mean_rmse": cv.mean_heldout_rmse,
                "recording_group_cv_se": cv.rmse_se,
                "selected_by_one_se_rule": bool(cv.selected_by_one_se_rule),
                "note": warning,
            }
        )
    pd.DataFrame(comparison_rows).to_csv(OUTPUT / "table3_candidate_model_comparison.csv", index=False)


def make_table_3_pdf(fits: pd.DataFrame, selection: pd.DataFrame) -> None:
    """Render the candidate-model comparison as a publication-ready table."""
    post_fits = fits[
        fits.split.eq("calibration") & fits.window.eq("post_0_10")
    ].set_index("model")
    cv_summary = selection.set_index("model")
    models = ["constant", "exponential", "gaussian", "stretched"]
    labels = {
        "constant": "Constant",
        "exponential": "Exponential",
        "gaussian": "Gaussian",
        "stretched": "Stretched exponential",
    }
    equations = {
        "constant": r"$b$",
        "exponential": r"$b+A\exp(-d/L)$",
        "gaussian": r"$b+A\exp[-\frac{1}{2}(d/L)^2]$",
        "stretched": r"$b+A\exp[-(d/L)^\alpha]$",
    }
    rows = []
    for model in models:
        fit = post_fits.loc[model]
        cv = cv_summary.loc[model]
        rows.append(
            [
                labels[model] + ("†" if model == "gaussian" else ""),
                equations[model],
                f"{fit.offset:.3f}",
                "—" if model == "constant" else f"{fit.amplitude:.3f}",
                "—" if model == "constant" else f"{fit.correlation_length_mm:.2f}" + ("*" if model == "exponential" else ""),
                "—" if model == "constant" else f"{fit.alpha:.2f}",
                f"{fit.weighted_rmse:.4f}",
                f"{cv.mean_heldout_rmse:.4f} ± {cv.rmse_se:.4f}",
            ]
        )

    fig, ax = plt.subplots(figsize=(7.2, 2.45), constrained_layout=True)
    ax.axis("off")
    ax.text(
        0.0,
        1.04,
        "Candidate models for distance-dependent binary-error correlation",
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Model",
            r"$\rho(d)$",
            r"$b$",
            r"$A$",
            r"$L$ (mm)",
            r"$\alpha$",
            "Fit RMSE",
            "Held-out CV RMSE",
        ],
        cellLoc="center",
        colLoc="center",
        loc="upper center",
        bbox=[0.0, 0.24, 1.0, 0.72],
        colWidths=[0.15, 0.24, 0.07, 0.07, 0.09, 0.07, 0.105, 0.165],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#B8BEC7")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor("#E8EDF3")
            cell.set_text_props(weight="bold", color=BLACK)
        elif row == 3:  # Gaussian row after the header.
            cell.set_facecolor("#FFF1E6")
            cell.set_text_props(weight="bold" if col == 0 else "normal", color=BLACK)
        else:
            cell.set_facecolor("white")
            cell.set_text_props(color=BLACK)
        if col in (0, 1):
            cell._loc = "left"
            cell.PAD = 0.035
    ax.text(
        0.0,
        0.16,
        "Fit RMSE: calibration data, pooled 0–10 ms window.  Held-out CV RMSE: mean ± SE across source-recording folds and post-onset windows.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        va="top",
    )
    ax.text(
        0.0,
        0.075,
        "* Exponential $L$ reached the 50-mm upper fit bound; its parameters are weakly identified.   † Selected by the one-SE rule.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        va="top",
    )
    save_all(fig, "table3_candidate_model_comparison")


def write_guide(report: dict, fits: pd.DataFrame, heldout: pd.DataFrame, simulation_rmse: pd.DataFrame) -> None:
    fit = gaussian_fit_row(fits, "calibration", "post_0_10")
    heldout_post = heldout[heldout.window.eq("post_0_10")].set_index("evaluation_split")
    sim_post = simulation_rmse[simulation_rmse.window.eq("post_0_10")].set_index("real_split")
    text = f"""# 論文用・距離依存Error Correlation図

すべて英語表記。PDF/SVGはベクター形式、PNGは600 dpiで出力した。

## Figure 1: Empirical distance dependence

Google MAIN calibrationのevent後0--10 msにおけるbinary error correlationとGaussian近似。
下段は実測値から近似値を引いたresidual。記録単位bootstrap 95%区間を表示している。

主要結果: `b={fit.offset:.4f}`, `A={fit.amplitude:.4f}`, `L={fit.correlation_length_mm:.2f} mm`。

## Figure 2: Recording-group model selection

同じ元記録がtrainとheld-outに混ざらない5-fold CV。丸は各fold、菱形は平均±SE。
Gaussianはone-SE ruleで採用されたが、Gaussian、exponential、stretchedの差は非常に小さい。

## Figure 3: Temporal parameter evolution

Gaussian式のoffset `b`、local amplitude `A`、correlation length `L`の時間変化。
横方向のerror barは各時間window、縦方向は記録単位bootstrap 95%区間。

## Figure 4: Calibration-frozen held-out evaluation

Calibrationで決めた式を変更せずvalidation/testへ適用した結果。

- Validation RMSE: `{heldout_post.loc['validation', 'weighted_rmse']:.5f}`
- Test RMSE: `{heldout_post.loc['test', 'weighted_rmse']:.5f}`

## Figure 5: Real versus simulation

実MAIN calibrationとv5 simulationに同じbinary-correlation推定を適用した直接比較。
下段は`simulation - real`。0--10 ms curve RMSEは
`{sim_post.loc['calibration', 'weighted_rmse']:.5f}`。

## Figure 6: Simulation mismatch by time

simulation-to-real RMSEを時間window別・split別に表示。どの時間領域で差が大きいかを示す。

## Supplementary Figure 1

5つの独立時間windowと0--10 ms pooled windowの距離相関曲線。

## Figure 7 / Supplementary Figure 2

Constant、exponential、Gaussian、stretched exponentialの曲線と残差を直接比較。
Exponentialの0--10 ms calibration fitでは`L`が上限50 mmへ達しており、個々のパラメータは安定に
識別できない。一方、観測範囲内の予測曲線とCV誤差はGaussianやstretchedに近い。

## 注意

- 測定対象は最終0/1 errorの同期Pearson correlation。
- simulator内部のlatent Gaussian covarianceそのものではない。
- Gaussianは唯一正しい形だと確定したわけではない。
- testは今回のmodel selectionには未使用だが、プロジェクト全体では過去に確認済みであり、完全に新しいblind testではない。
- MAINの時間分解能ではmicrosecond wavefrontを直接評価できない。
"""
    (OUTPUT / "README_JA.md").write_text(text)


def main() -> None:
    configure_style()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    correlations = pd.read_csv(SOURCE / "correlation_by_distance.csv")
    fits = pd.read_csv(SOURCE / "descriptive_model_fits.csv")
    selection = pd.read_csv(SOURCE / "model_selection_summary.csv")
    cv = pd.read_csv(SOURCE / "calibration_group_cv.csv")
    heldout = pd.read_csv(SOURCE / "heldout_prediction.csv")
    intervals = pd.read_csv(SOURCE / "parameter_confidence_intervals.csv")
    simulation = pd.read_csv(SOURCE / "simulation_correlation_by_distance.csv")
    simulation_rmse = pd.read_csv(SOURCE / "simulation_vs_real_rmse.csv")
    report = json.loads((SOURCE / "report.json").read_text())

    make_figure_1(correlations, fits, report)
    make_figure_2(cv, selection)
    make_figure_3(fits, intervals)
    make_figure_4(correlations, fits, heldout)
    make_figure_5(correlations, simulation, fits)
    make_figure_6(simulation_rmse)
    make_figure_7(correlations, fits)
    make_figure_s1(correlations, fits)
    make_figure_s2(correlations, fits, selection)
    make_tables(fits, intervals, heldout, simulation_rmse, selection)
    make_table_3_pdf(fits, selection)
    write_guide(report, fits, heldout, simulation_rmse)
    print(f"Saved publication figures and tables to {OUTPUT}")


if __name__ == "__main__":
    main()
