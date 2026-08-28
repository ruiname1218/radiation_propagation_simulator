#!/usr/bin/env python3
"""Distance-dependent binary-error correlation analysis for FAST events.

FAST contains only three high-time-resolution event recordings.  Therefore,
model assessment leaves out one complete event at a time; individual 3-us
samples from the same event are never split between training and evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_distance_correlation import (
    DISTANCE_EDGES_MM,
    MODEL_COMPLEXITY,
    binary_connected_correlation,
    curve_value,
    fit_curve,
)
from analyze_fast import COORDS, DT_US, load_fast


BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"
BLACK = "#202124"
LIGHT_GREY = "#D9D9D9"

WINDOWS_MS = {
    "onset_0_0.3": (0.0, 0.3),
    "early_0.3_1": (0.3, 1.0),
    "mid_1_3": (1.0, 3.0),
    "recovery_3_5": (3.0, 5.0),
    "late_5_10": (5.0, 10.0),
    "post_0_10": (0.0, 10.0),
}
WINDOW_LABELS = {
    "onset_0_0.3": "0–0.3 ms",
    "early_0.3_1": "0.3–1 ms",
    "mid_1_3": "1–3 ms",
    "recovery_3_5": "3–5 ms",
    "late_5_10": "5–10 ms",
    "post_0_10": "0–10 ms",
}
MODEL_ORDER = ["constant", "exponential", "gaussian", "stretched"]
MODEL_LABELS = {
    "constant": "Constant",
    "exponential": "Exponential",
    "gaussian": "Gaussian",
    "stretched": "Stretched exponential",
}
MODEL_STYLES = {
    "constant": (GREY, ":"),
    "exponential": (ORANGE, "-."),
    "gaussian": (VERMILLION, "-"),
    "stretched": (PURPLE, "--"),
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
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.2,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.55, alpha=0.65)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.16, 1.08, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def save_all(fig: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output / f"{stem}.svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def distance_curve(samples: np.ndarray) -> pd.DataFrame:
    covariance, correlation = binary_connected_correlation(samples)
    upper = np.triu_indices(len(COORDS), 1)
    pair_distance = np.linalg.norm(COORDS[:, None, :] - COORDS[None, :, :], axis=2)[upper]
    pair_covariance = covariance[upper]
    pair_correlation = correlation[upper]
    rows = []
    for index, (low, high) in enumerate(zip(DISTANCE_EDGES_MM[:-1], DISTANCE_EDGES_MM[1:])):
        selected = (
            (pair_distance >= low)
            & (pair_distance < high)
            & np.isfinite(pair_correlation)
        )
        rows.append(
            {
                "distance_bin": index,
                "distance_low_mm": low,
                "distance_high_mm": high,
                "distance_mean_mm": float(pair_distance[selected].mean()),
                "pair_count": int(selected.sum()),
                "sample_count": int(len(samples)),
                "connected_covariance": float(pair_covariance[selected].mean()),
                "pearson_correlation": float(pair_correlation[selected].mean()),
                "pair_correlation_sd": float(pair_correlation[selected].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def slice_window(event: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    start = int(round(start_ms * 1000.0 / DT_US))
    end = int(round(end_ms * 1000.0 / DT_US))
    return event[start:end]


def equal_event_mean_curve(event_curves: list[pd.DataFrame]) -> pd.DataFrame:
    """Average correlations estimated within events, avoiding pooled confounding."""
    if not event_curves:
        raise ValueError("at least one event curve is required")
    result = event_curves[0].copy()
    correlations = np.vstack([curve.pearson_correlation.to_numpy() for curve in event_curves])
    covariances = np.vstack([curve.connected_covariance.to_numpy() for curve in event_curves])
    result["pearson_correlation"] = correlations.mean(axis=0)
    result["connected_covariance"] = covariances.mean(axis=0)
    result["event_correlation_sd"] = (
        correlations.std(axis=0, ddof=1) if len(event_curves) > 1 else np.nan
    )
    result["sample_count"] = int(sum(curve.sample_count.iloc[0] for curve in event_curves))
    return result


def theta_from_fit(model: str, fit: pd.Series | dict[str, float]) -> np.ndarray:
    if model == "constant":
        return np.asarray([fit["offset"]], dtype=float)
    return np.asarray(
        [fit["offset"], fit["amplitude"], fit["correlation_length_mm"], fit["alpha"]],
        dtype=float,
    )


def weighted_curve_rmse(observed: pd.DataFrame, prediction: np.ndarray) -> float:
    weights = np.sqrt(observed.pair_count.to_numpy())
    return float(
        np.sqrt(
            np.average(
                np.square(prediction - observed.pearson_correlation.to_numpy()),
                weights=weights,
            )
        )
    )


def load_aligned_events(input_dir: Path, summary_path: Path) -> tuple[list[np.ndarray], pd.DataFrame]:
    summary = pd.read_csv(summary_path).sort_values("event")
    events = []
    required_cycles = int(round(10.0 * 1000.0 / DT_US))
    for row in summary.itertuples(index=False):
        errors = load_fast(input_dir / row.file)
        onset = int(row.onset_cycle)
        if onset + required_cycles > len(errors):
            raise ValueError(f"{row.file} does not contain 10 ms after onset")
        events.append(errors[onset : onset + required_cycles].copy())
        del errors
    return events, summary


def compute_curves(events: list[np.ndarray]) -> tuple[pd.DataFrame, dict[str, dict[int | str, pd.DataFrame]]]:
    rows = []
    nested: dict[str, dict[int | str, pd.DataFrame]] = {}
    for window, (start, end) in WINDOWS_MS.items():
        nested[window] = {}
        samples_by_event = []
        for event_index, event in enumerate(events):
            samples = slice_window(event, start, end)
            samples_by_event.append(samples)
            curve = distance_curve(samples)
            nested[window][event_index] = curve
            event_curve = curve.copy()
            event_curve["event"] = event_index
            event_curve["window"] = window
            event_curve["aggregation"] = "single_event"
            rows.append(event_curve)
        pooled = distance_curve(np.concatenate(samples_by_event, axis=0))
        nested[window]["pooled"] = pooled
        pooled_curve = pooled.copy()
        pooled_curve["event"] = -1
        pooled_curve["window"] = window
        pooled_curve["aggregation"] = "pooled_samples"
        rows.append(pooled_curve)
        mean_curve = equal_event_mean_curve(
            [nested[window][index] for index in range(len(events))]
        )
        nested[window]["event_mean"] = mean_curve
        mean_curve["event"] = -2
        mean_curve["window"] = window
        mean_curve["aggregation"] = "equal_event_mean"
        rows.append(mean_curve)
    return pd.concat(rows, ignore_index=True), nested


def leave_one_event_out(
    events: list[np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, str, float]:
    rows = []
    start, end = WINDOWS_MS["post_0_10"]
    for heldout in range(len(events)):
        heldout_samples = slice_window(events[heldout], start, end)
        training_curve = equal_event_mean_curve(
            [
                distance_curve(slice_window(event, start, end))
                for index, event in enumerate(events)
                if index != heldout
            ]
        )
        heldout_curve = distance_curve(heldout_samples)
        for model in MODEL_ORDER:
            fit = fit_curve(model, training_curve)
            prediction = curve_value(
                model,
                heldout_curve.distance_mean_mm.to_numpy(),
                theta_from_fit(model, fit),
            )
            rows.append(
                {
                    "heldout_event": heldout,
                    "training_events": ";".join(str(i) for i in range(len(events)) if i != heldout),
                    "model": model,
                    "complexity": MODEL_COMPLEXITY[model],
                    "heldout_rmse": weighted_curve_rmse(heldout_curve, prediction),
                    **{f"training_{key}": value for key, value in fit.items() if key != "model"},
                }
            )
    loo = pd.DataFrame(rows)
    summary = (
        loo.groupby(["model", "complexity"])
        .agg(
            mean_heldout_rmse=("heldout_rmse", "mean"),
            rmse_se=("heldout_rmse", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        )
        .reset_index()
    )
    best = summary.loc[summary.mean_heldout_rmse.idxmin()]
    threshold = float(best.mean_heldout_rmse + best.rmse_se)
    selected = str(
        summary[summary.mean_heldout_rmse <= threshold]
        .sort_values(["complexity", "mean_heldout_rmse", "model"])
        .iloc[0]
        .model
    )
    summary["selected_by_one_se_rule"] = summary.model.eq(selected)
    return loo, summary, selected, threshold


def event_mean_fits(curves: dict[str, dict[int | str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for window in WINDOWS_MS:
        curve = curves[window]["event_mean"]
        for model in MODEL_ORDER:
            rows.append({"window": window, **fit_curve(model, curve)})
    return pd.DataFrame(rows)


def make_raw_figure(
    output: Path,
    curves: dict[str, dict[int | str, pd.DataFrame]],
    summary: pd.DataFrame,
) -> None:
    event_colors = [BLUE, ORANGE, GREEN]
    fig, ax = plt.subplots(figsize=(3.45, 2.85), constrained_layout=True)
    for event, color in enumerate(event_colors):
        curve = curves["post_0_10"][event]
        ax.plot(
            curve.distance_mean_mm,
            curve.pearson_correlation,
            "o--",
            color=color,
            alpha=0.78,
            label=f"FAST event {event}",
        )
    event_mean = curves["post_0_10"]["event_mean"]
    ax.plot(
        event_mean.distance_mean_mm,
        event_mean.pearson_correlation,
        "D-",
        color=BLACK,
        markerfacecolor="white",
        markeredgewidth=1.0,
        linewidth=1.8,
        label="Equal-event mean",
    )
    ax.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    ax.set_xlim(0.7, 6.25)
    all_y = np.concatenate(
        [curves["post_0_10"][event].pearson_correlation.to_numpy() for event in range(3)]
    )
    margin = max(0.015, 0.12 * (all_y.max() - all_y.min()))
    ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
    ax.legend(loc="best")
    ax.text(
        0.04,
        0.06,
        "Direct 0/1 measurement; no fitted model\n3 events; 3-µs sampling; 0–10 ms",
        transform=ax.transAxes,
        fontsize=7.2,
        va="bottom",
    )
    clean_axis(ax)
    save_all(fig, output, "fig1_fast_raw_distance_correlation")


def make_model_figure(
    output: Path,
    curves: dict[str, dict[int | str, pd.DataFrame]],
    fits: pd.DataFrame,
    loo: pd.DataFrame,
    summary: pd.DataFrame,
    selected: str,
    threshold: float,
) -> None:
    event_mean = curves["post_0_10"]["event_mean"]
    post_fits = fits[fits.window.eq("post_0_10")].set_index("model")
    dense_x = np.linspace(0.75, 6.2, 400)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    ax, ax_cv = axes
    ax.plot(
        event_mean.distance_mean_mm,
        event_mean.pearson_correlation,
        "o",
        color=BLUE,
        label="FAST event mean",
        zorder=5,
    )
    for model in MODEL_ORDER:
        row = post_fits.loc[model]
        color, linestyle = MODEL_STYLES[model]
        ax.plot(
            dense_x,
            curve_value(model, dense_x, theta_from_fit(model, row)),
            color=color,
            linestyle=linestyle,
            label=MODEL_LABELS[model],
        )
    ax.set_xlabel("Qubit-pair distance, $d$ (mm)")
    ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    ax.set_xlim(0.7, 6.25)
    ax.legend(loc="best", fontsize=6.8)
    clean_axis(ax)
    panel_label(ax, "a")

    summary_indexed = summary.set_index("model")
    for x, model in enumerate(MODEL_ORDER):
        values = loo.loc[loo.model.eq(model), "heldout_rmse"].to_numpy()
        color = VERMILLION if model == selected else GREY
        ax_cv.scatter(
            np.full(len(values), x) + np.linspace(-0.08, 0.08, len(values)),
            values,
            color=color,
            alpha=0.72,
            s=18,
            zorder=2,
        )
        row = summary_indexed.loc[model]
        ax_cv.errorbar(
            x,
            row.mean_heldout_rmse,
            yerr=row.rmse_se,
            fmt="D",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
            capsize=3,
            zorder=4,
        )
    ax_cv.axhline(threshold, color=BLACK, linestyle="--", linewidth=0.8, label="One-SE threshold")
    ax_cv.set_xticks(np.arange(len(MODEL_ORDER)), [MODEL_LABELS[m] for m in MODEL_ORDER], rotation=22)
    ax_cv.set_ylabel("Leave-one-event-out RMSE")
    ax_cv.set_ylim(bottom=0)
    ax_cv.legend(loc="upper right")
    clean_axis(ax_cv)
    panel_label(ax_cv, "b")
    save_all(fig, output, "fig2_fast_candidate_model_comparison")


def make_time_figure(
    output: Path,
    curves: dict[str, dict[int | str, pd.DataFrame]],
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), constrained_layout=True, sharex=True)
    event_colors = [BLUE, ORANGE, GREEN]
    for label, ax, window in zip("abcdef", axes.flat, WINDOWS_MS):
        for event, color in enumerate(event_colors):
            curve = curves[window][event]
            ax.plot(
                curve.distance_mean_mm,
                curve.pearson_correlation,
                "o--",
                color=color,
                alpha=0.62,
                label=f"Event {event}",
            )
        event_mean = curves[window]["event_mean"]
        ax.plot(
            event_mean.distance_mean_mm,
            event_mean.pearson_correlation,
            "D-",
            color=BLACK,
            markerfacecolor="white",
            linewidth=1.7,
            label="Event mean",
        )
        ax.set_title(WINDOW_LABELS[window], pad=3)
        ax.set_xlim(0.7, 6.25)
        clean_axis(ax)
        panel_label(ax, label)
    for ax in axes[-1, :]:
        ax.set_xlabel("Qubit-pair distance (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Binary-error correlation, $\rho(d)$")
    axes[0, 0].legend(loc="best", fontsize=6.5)
    save_all(fig, output, "fig3_fast_time_resolved_distance_correlation")


def make_model_table(
    output: Path,
    fits: pd.DataFrame,
    summary: pd.DataFrame,
    selected: str,
) -> None:
    post_fits = fits[fits.window.eq("post_0_10")].set_index("model")
    cv = summary.set_index("model")
    equations = {
        "constant": r"$b$",
        "exponential": r"$b+A\exp(-d/L)$",
        "gaussian": r"$b+A\exp[-\frac{1}{2}(d/L)^2]$",
        "stretched": r"$b+A\exp[-(d/L)^\alpha]$",
    }
    rows = []
    csv_rows = []
    for model in MODEL_ORDER:
        fit = post_fits.loc[model]
        row = cv.loc[model]
        rows.append(
            [
                MODEL_LABELS[model] + ("†" if model == selected else ""),
                equations[model],
                f"{fit.offset:.3f}",
                "—" if model == "constant" else f"{fit.amplitude:.3f}",
                "—" if model == "constant" else f"{fit.correlation_length_mm:.2f}" + ("*" if np.isclose(fit.correlation_length_mm, 50.0, atol=1e-3) else ""),
                "—" if model == "constant" else f"{fit.alpha:.2f}",
                f"{fit.weighted_rmse:.4f}",
                f"{row.mean_heldout_rmse:.4f} ± {row.rmse_se:.4f}",
            ]
        )
        csv_rows.append(
            {
                "model": model,
                "offset_b": fit.offset,
                "amplitude_A": fit.amplitude,
                "correlation_length_L_mm": fit.correlation_length_mm,
                "alpha": fit.alpha,
                "event_mean_fit_rmse": fit.weighted_rmse,
                "leave_one_event_out_mean_rmse": row.mean_heldout_rmse,
                "leave_one_event_out_rmse_se": row.rmse_se,
                "selected_by_one_se_rule": bool(row.selected_by_one_se_rule),
            }
        )
    pd.DataFrame(csv_rows).to_csv(output / "table1_fast_candidate_model_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 2.5), constrained_layout=True)
    ax.axis("off")
    ax.text(
        0.0,
        1.04,
        "FAST candidate models for distance-dependent binary-error correlation",
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )
    table = ax.table(
        cellText=rows,
        colLabels=["Model", r"$\rho(d)$", r"$b$", r"$A$", r"$L$ (mm)", r"$\alpha$", "Fit RMSE", "LOEO RMSE"],
        cellLoc="center",
        colLoc="center",
        bbox=[0.0, 0.24, 1.0, 0.72],
        colWidths=[0.15, 0.24, 0.07, 0.07, 0.09, 0.07, 0.105, 0.165],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.2)
    selected_row = MODEL_ORDER.index(selected) + 1
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#B8BEC7")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor("#E8EDF3")
            cell.set_text_props(weight="bold")
        elif row == selected_row:
            cell.set_facecolor("#FFF1E6")
            cell.set_text_props(weight="bold" if col == 0 else "normal")
        else:
            cell.set_facecolor("white")
    ax.text(
        0.0,
        0.16,
        "Fit RMSE: equal-event mean, 0–10 ms. LOEO RMSE: mean ± SE after leaving out each complete FAST event.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        va="top",
    )
    ax.text(
        0.0,
        0.075,
        "* Parameter reached the 50-mm fit bound.  † Lowest-complexity model within one SE of the minimum LOEO RMSE.",
        transform=ax.transAxes,
        fontsize=6.8,
        color=GREY,
        va="top",
    )
    save_all(fig, output, "table1_fast_candidate_model_comparison")


def write_report(
    output: Path,
    summary: pd.DataFrame,
    fits: pd.DataFrame,
    selected: str,
    event_summary: pd.DataFrame,
) -> None:
    post = fits[fits.window.eq("post_0_10")].set_index("model")
    cv = summary.set_index("model")
    lines = [
        "# FAST distance-dependent binary-error correlation",
        "",
        "## データと評価方法",
        "",
        f"- FASTの{len(event_summary)}イベント、26 qubit、3 us sampling",
        "- 各イベントの検出onset後0--10 msを解析",
        "- correlationは最終0/1 errorから直接計算",
        "- 評価は1イベント全体を外すleave-one-event-out (LOEO)",
        "- FASTは3イベントのみなので、精密な95%母集団区間は主張しない",
        "",
        "## モデル比較",
        "",
        "| Model | event-mean fit RMSE | LOEO RMSE mean ± SE |",
        "|---|---:|---:|",
    ]
    for model in MODEL_ORDER:
        lines.append(
            f"| {MODEL_LABELS[model]}{' (selected)' if model == selected else ''} "
            f"| {post.loc[model, 'weighted_rmse']:.5f} "
            f"| {cv.loc[model, 'mean_heldout_rmse']:.5f} ± {cv.loc[model, 'rmse_se']:.5f} |"
        )
    lines += [
        "",
        f"one-SE ruleで選ばれたモデル: `{selected}`。",
        "",
        "## 解釈上の注意",
        "",
        "- FASTはイベント数が3なので、MAINよりイベント間のばらつきの影響が大きい。",
        "- 各イベント内でcorrelationを計算してから等重み平均し、イベント単純連結によるSimpson's paradoxを避けた。",
        "- 0--10 msをまとめたcorrelationには、局所相関だけでなく各イベント内の共通temporal envelopeも含まれる。",
        "- 時間点は3 usごとだが独立試行ではないため、時間点数をイベント数として扱っていない。",
        "- この解析は波面速度そのものではなく、同期binary error correlationの距離依存性を測る。",
        "",
    ]
    (output / "RESULT_JA.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="extracted/FAST_DATASETS")
    parser.add_argument("--event-summary", default="analysis_results/fast_event_summary.csv")
    parser.add_argument("--output", default="fast_distance_correlation_analysis")
    args = parser.parse_args()
    input_dir = Path(args.input)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    configure_style()

    events, event_summary = load_aligned_events(input_dir, Path(args.event_summary))
    correlation_table, curves = compute_curves(events)
    fits = event_mean_fits(curves)
    loo, summary, selected, threshold = leave_one_event_out(events)

    correlation_table.to_csv(output / "fast_correlation_by_distance.csv", index=False)
    fits.to_csv(output / "fast_event_mean_model_fits.csv", index=False)
    loo.to_csv(output / "fast_leave_one_event_out.csv", index=False)
    summary.to_csv(output / "fast_model_selection_summary.csv", index=False)

    make_raw_figure(output, curves, summary)
    make_model_figure(output, curves, fits, loo, summary, selected, threshold)
    make_time_figure(output, curves)
    make_model_table(output, fits, summary, selected)
    write_report(output, summary, fits, selected, event_summary)

    print(summary.to_string(index=False))
    print("\nSelected by one-SE rule:", selected)
    print("\nEqual-event-mean 0-10 ms fits:\n", fits[fits.window.eq("post_0_10")].to_string(index=False))
    print(f"\nSaved FAST distance-correlation analysis to {output}")


if __name__ == "__main__":
    main()
