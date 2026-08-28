#!/usr/bin/env python3
"""Create bilingual evaluation figures for the experimental QP-ODE backend."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_main_event_bank import BIN_EDGES_MS, temporal_features


NAVY = "#0B1739"
TEXT = "#172033"
MUTED = "#5E6B7D"
GRID = "#D8E1EC"
REAL = "#E07826"
EMP = "#2878B5"
ODE = "#D54E4E"
CYAN = "#12A9C7"
PURPLE = "#7656C9"
GREEN = "#2C9B72"
BG = "#F7F9FC"


COPY = {
    "en": {
        "title": "QP-ODE backend evaluation: physics sanity and Google MAIN fidelity",
        "subtitle": "Curves: 53 held-out real events and 64 matched-seed simulations | Metrics: 256 simulations per model",
        "a": "Held-out MAIN: absolute response",
        "b": "Held-out MAIN: normalized decay shape",
        "c": "One simulated event: internal ODE chain",
        "d": "Held-out 95% coverage",
        "e": "Nearest-event RMSE (lower is better)",
        "f": "Distribution distance (lower is better)",
        "x": "time from detected onset (ms)",
        "raw_y": "error fraction",
        "shape_y": "normalized excess",
        "real": "53 real test events",
        "emp": "empirical backend",
        "ode": "QP-ODE backend",
        "raw": "absolute",
        "shape": "decay shape",
        "coverage_y": "fraction inside simulation 95%",
        "rmse_y": "mean nearest RMSE",
        "peak": "peak error\nfraction",
        "decay": "decay time",
        "distance_x": "Wasserstein distance (log scale)",
        "g": "QP generation g(t)",
        "xqp": "QP density x_qp(t)",
        "t1loss": "normalized T1 loss",
        "prad": "radiation error probability",
        "internal_y": "normalized value",
        "coverage_note": "Coverage must be read with RMSE; broad simulations can raise coverage.",
        "conclusion": "Result: the ODE backend is close on absolute response, but slightly worse on nearest shape and clearly worse on the decay-time distribution.",
        "status": "Current status: useful physics-informed experimental backend; not the recommended Google-data generator yet.",
        "footnote": "The test split was previously inspected but was not used to tune QP parameters. QP parameters and the observation mapping remain uncalibrated to Google QP measurements.",
    },
    "ja": {
        "title": "QP-ODE backendの性能評価：内部物理とGoogle MAIN再現性",
        "subtitle": "曲線：未使用実event 53件＋matched-seed simulation 64件｜指標：各model 256 simulation",
        "a": "未使用MAIN：絶対的な応答",
        "b": "未使用MAIN：正規化した減衰形状",
        "c": "1 simulation event：ODE内部の流れ",
        "d": "未使用eventの95% coverage",
        "e": "最近傍event RMSE（低いほど良い）",
        "f": "分布距離（低いほど良い）",
        "x": "検出されたonsetからの時間 (ms)",
        "raw_y": "error fraction",
        "shape_y": "正規化したexcess",
        "real": "実test event 53件",
        "emp": "従来のempirical backend",
        "ode": "QP-ODE backend",
        "raw": "絶対値",
        "shape": "減衰形状",
        "coverage_y": "simulation 95%内の割合",
        "rmse_y": "平均nearest RMSE",
        "peak": "peak error\nfraction",
        "decay": "decay time",
        "distance_x": "Wasserstein distance（log scale）",
        "g": "QP生成率 g(t)",
        "xqp": "QP密度 x_qp(t)",
        "t1loss": "正規化したT1低下",
        "prad": "放射線error確率",
        "internal_y": "正規化した値",
        "coverage_note": "coverageはRMSEと一緒に解釈します。分布を広げてもcoverageは上がります。",
        "conclusion": "結果：ODE版は絶対応答では従来版に近い一方、最近傍shapeは少し悪く、decay-time分布は明確に悪化しました。",
        "status": "現在の位置づけ：物理検討用のexperimental backend。Google data生成の推奨defaultではありません。",
        "footnote": "test splitは過去に閲覧済みですがQP parameter調整には不使用。QP parameterと観測変換はGoogleのQP測定へ未較正です。",
    },
}


def configure_font(lang: str) -> None:
    if lang == "ja":
        font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
        if font_path.exists():
            fm.fontManager.addfont(font_path)
            plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["axes.titleweight"] = "bold"


def style_axis(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.65)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def panel_label(ax, label: str) -> None:
    ax.text(-0.10, 1.08, label, transform=ax.transAxes, fontsize=17,
            fontweight="bold", color=NAVY, va="top")


def quantile_profile(ax, midpoint, values, label, color, alpha=0.14, linewidth=2.2):
    q05, median, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(midpoint, q05, q95, color=color, alpha=alpha, linewidth=0)
    ax.plot(midpoint, median, color=color, linewidth=linewidth, label=label)
    return q05, median, q95


def normalized_trace(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    maximum = np.nanmax(values)
    return values / maximum if maximum > 0 else np.zeros_like(values)


def build_figure(
    lang: str,
    real_path: Path,
    metadata_path: Path,
    empirical_path: Path,
    ode_path: Path,
    fidelity_path: Path,
    scalar_path: Path,
    parameter_path: Path,
    output_base: Path,
) -> None:
    configure_font(lang)
    c = COPY[lang]

    real_archive = np.load(real_path)
    empirical_archive = np.load(empirical_path)
    ode_archive = np.load(ode_path)
    metadata = pd.read_csv(metadata_path)
    fidelity = pd.read_csv(fidelity_path)
    scalars = pd.read_csv(scalar_path)
    parameters = pd.read_csv(parameter_path)

    real_features = temporal_features(real_archive["observations"], real_archive["time_ms"])
    empirical_features = temporal_features(
        empirical_archive["observations"][: len(ode_archive["observations"])],
        empirical_archive["time_ms"],
    )
    ode_features = temporal_features(ode_archive["observations"], ode_archive["time_ms"])
    test_indices = np.flatnonzero(metadata["split"].eq("test"))
    midpoint = (BIN_EDGES_MS[:-1] + BIN_EDGES_MS[1:]) / 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.065, right=0.975, top=0.865, bottom=0.145,
                        wspace=0.28, hspace=0.36)
    fig.text(0.055, 0.955, c["title"], fontsize=22, fontweight="bold", color=NAVY, va="top")
    fig.text(0.055, 0.915, c["subtitle"], fontsize=11.5, color=MUTED, va="top")

    for axis, group, title, ylabel, letter in (
        (axes[0, 0], "raw", c["a"], c["raw_y"], "A"),
        (axes[0, 1], "normalized_shape", c["b"], c["shape_y"], "B"),
    ):
        style_axis(axis)
        quantile_profile(axis, midpoint, real_features[group][test_indices], c["real"], REAL, 0.12, 2.5)
        quantile_profile(axis, midpoint, empirical_features[group], c["emp"], EMP, 0.10, 2.0)
        quantile_profile(axis, midpoint, ode_features[group], c["ode"], ODE, 0.10, 2.0)
        axis.set(title=title, xlabel=c["x"], ylabel=ylabel, xlim=(0, 40))
        axis.legend(frameon=False, fontsize=8.2, loc="best")
        panel_label(axis, letter)

    # Pick an event near the median achieved peak and its most affected qubit.
    finite_peak = parameters["achieved_peak_error_fraction"].to_numpy(float)
    representative = int(np.nanargmin(np.abs(finite_peak - np.nanmedian(finite_peak))))
    radiation = ode_archive["radiation_probability"][representative]
    _, qubit = np.unravel_index(np.nanargmax(radiation), radiation.shape)
    time = ode_archive["time_ms"]
    selected = (time >= -1.0) & (time <= 40.0)
    g = ode_archive["qp_generation_rate_per_us"][representative, :, qubit]
    x_qp = ode_archive["x_qp"][representative, :, qubit]
    t1 = ode_archive["t1_us"][representative, :, qubit]
    baseline_t1 = float(np.median(t1[time < 0]))
    t1_loss = np.maximum(baseline_t1 - t1, 0.0)

    axis = axes[0, 2]
    style_axis(axis)
    axis.plot(time[selected], normalized_trace(g)[selected], color=CYAN, lw=2.2, label=c["g"])
    axis.plot(time[selected], normalized_trace(x_qp)[selected], color=ODE, lw=2.2, label=c["xqp"])
    axis.plot(time[selected], normalized_trace(t1_loss)[selected], color=EMP, lw=2.2, label=c["t1loss"])
    axis.plot(time[selected], radiation[selected, qubit], color=PURPLE, lw=2.2, label=c["prad"])
    axis.axvline(0, color=MUTED, ls="--", lw=1.0)
    axis.set(title=c["c"], xlabel=c["x"], ylabel=c["internal_y"], xlim=(-1, 40), ylim=(-0.03, 1.05))
    axis.legend(frameon=False, fontsize=8.0, loc="upper right")
    panel_label(axis, "C")

    test_fidelity = fidelity[fidelity["split"].eq("test")].copy()
    model_order = ["empirical_v5", "qp_ode_v5"]
    group_order = ["raw", "normalized_shape"]
    labels = [c["raw"], c["shape"]]
    colors = [EMP, ODE]
    xloc = np.arange(2)
    width = 0.34

    axis = axes[1, 0]
    style_axis(axis)
    for j, (model, color, legend_label) in enumerate(zip(model_order, colors, [c["emp"], c["ode"]])):
        values = []
        counts = []
        for group in group_order:
            row = test_fidelity[(test_fidelity.model == model) & (test_fidelity.feature_group == group)].iloc[0]
            values.append(float(row.inside_95pct_fraction))
            counts.append(f"{int(row.inside_95pct)}/{int(row.real_events)}")
        bars = axis.bar(xloc + (j - 0.5)*width, values, width, color=color, alpha=0.92, label=legend_label)
        for bar, count in zip(bars, counts):
            axis.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.018, count,
                      ha="center", va="bottom", fontsize=9, fontweight="bold", color=color)
    axis.axhline(0.95, color=NAVY, ls="--", lw=1.2, label="95%")
    axis.set(title=c["d"], ylabel=c["coverage_y"], xticks=xloc, xticklabels=labels, ylim=(0, 1.08))
    axis.legend(frameon=False, fontsize=7.8, loc="lower right")
    panel_label(axis, "D")

    axis = axes[1, 1]
    style_axis(axis)
    for j, (model, color, legend_label) in enumerate(zip(model_order, colors, [c["emp"], c["ode"]])):
        values = [
            float(test_fidelity[(test_fidelity.model == model) & (test_fidelity.feature_group == group)]
                  .iloc[0].mean_nearest_rmse)
            for group in group_order
        ]
        bars = axis.bar(xloc + (j - 0.5)*width, values, width, color=color, alpha=0.92, label=legend_label)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width()/2, value + 0.004, f"{value:.3f}",
                      ha="center", va="bottom", fontsize=8.5, color=color)
    axis.set(title=c["e"], ylabel=c["rmse_y"], xticks=xloc, xticklabels=labels, ylim=(0, 0.18))
    axis.legend(frameon=False, fontsize=8.0)
    panel_label(axis, "E")

    axis = axes[1, 2]
    style_axis(axis)
    test_scalars = scalars[scalars["split"].eq("test")]
    metric_order = ["peak_0_5ms_error_fraction", "decay_tau_ms_0_40ms_fit"]
    metric_labels = [c["peak"], c["decay"]]
    yloc = np.arange(2)
    for j, (model, color, legend_label) in enumerate(zip(model_order, colors, [c["emp"], c["ode"]])):
        values = [
            float(test_scalars[(test_scalars.model == model) & (test_scalars.metric == metric)]
                  .iloc[0].wasserstein_distance)
            for metric in metric_order
        ]
        bars = axis.barh(yloc + (j - 0.5)*width, values, width, color=color, alpha=0.92, label=legend_label)
        for bar, value in zip(bars, values):
            axis.text(value * 1.06, bar.get_y() + bar.get_height()/2, f"{value:.3g}",
                      ha="left", va="center", fontsize=8.5, color=color)
    axis.set_xscale("log")
    axis.set(title=c["f"], xlabel=c["distance_x"], yticks=yloc, yticklabels=metric_labels)
    axis.legend(frameon=False, fontsize=8.0, loc="lower right")
    panel_label(axis, "F")

    fig.text(0.055, 0.085, c["conclusion"], fontsize=11.0, color=NAVY,
             fontweight="bold", va="center")
    fig.text(0.055, 0.057, c["status"], fontsize=9.8, color=ODE, va="center")
    fig.text(0.055, 0.026, c["footnote"], fontsize=7.6, color=MUTED, va="center")

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=220, facecolor=fig.get_facecolor())
    fig.savefig(output_base.with_suffix(".svg"), facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_temporal_features.csv")
    parser.add_argument("--empirical", default="qp_ode_evaluation/empirical_v5/simulated_events.npz")
    parser.add_argument("--ode", default="qp_ode_evaluation/qp_ode_v5/simulated_events.npz")
    parser.add_argument("--parameters", default="qp_ode_evaluation/qp_ode_v5/true_parameters.csv")
    parser.add_argument("--fidelity", default="qp_ode_validation/fidelity_summary.csv")
    parser.add_argument("--scalars", default="qp_ode_validation/scalar_comparison.csv")
    parser.add_argument("--output-dir", default="qp_ode_evaluation")
    parser.add_argument("--language", choices=("en", "ja", "both"), default="both")
    args = parser.parse_args()
    common = dict(
        real_path=Path(args.real), metadata_path=Path(args.metadata),
        empirical_path=Path(args.empirical), ode_path=Path(args.ode),
        fidelity_path=Path(args.fidelity), scalar_path=Path(args.scalars),
        parameter_path=Path(args.parameters),
    )
    output = Path(args.output_dir)
    if args.language in ("en", "both"):
        build_figure("en", output_base=output / "qp_ode_evaluation_en", **common)
        print(output / "qp_ode_evaluation_en.png")
        print(output / "qp_ode_evaluation_en.svg")
    if args.language in ("ja", "both"):
        build_figure("ja", output_base=output / "qp_ode_evaluation_ja", **common)
        print(output / "qp_ode_evaluation_ja.png")
        print(output / "qp_ode_evaluation_ja.svg")


if __name__ == "__main__":
    main()
