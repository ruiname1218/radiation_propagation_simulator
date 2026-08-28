#!/usr/bin/env python3
"""Create a beginner-friendly Japanese summary of distance correlation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analyze_distance_correlation import curve_value


SOURCE = Path("distance_correlation_analysis")
OUTPUT = SOURCE / "distance_correlation_summary_ja.png"
BG = "#F4F7FB"
PANEL = "#FFFFFF"
INK = "#172235"
MUTED = "#5D6B7E"
BLUE = "#2878D0"
CYAN = "#1BA3B6"
GREEN = "#2E9D70"
ORANGE = "#E98332"
RED = "#D94F57"
GRID = "#DCE4EE"


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans CJK JP", "Noto Sans CJK TC", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
)


def panel(fig, rect, title, subtitle=None, accent=BLUE):
    ax = fig.add_axes(rect)
    # Keep all panel annotations in a stable 0--1 coordinate system.  Without
    # explicit limits, the short accent line can autoscale the otherwise
    # axis-free panel and stretch across neighbouring content.
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=PANEL,
            edgecolor=GRID,
            linewidth=1.2,
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    ax.text(0.035, 0.92, title, color=INK, fontsize=14, fontweight="bold", va="top")
    ax.plot(
        [0.035, 0.16],
        [0.86, 0.86],
        color=accent,
        lw=4,
        solid_capstyle="round",
        transform=ax.transAxes,
        clip_on=False,
    )
    if subtitle:
        ax.text(0.035, 0.81, subtitle, color=MUTED, fontsize=9.5, va="top")
    return ax


def add_chart(fig, rect):
    ax = fig.add_axes(rect, facecolor="none")
    ax.grid(True, color=GRID, alpha=0.8, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A9B5C4")
    ax.tick_params(colors=INK, labelsize=9)
    return ax


def workflow_box(ax, x, title, body, color):
    width = 0.165
    ax.add_patch(
        FancyBboxPatch(
            (x, 0.17),
            width,
            0.50,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=color + "16",
            edgecolor=color,
            linewidth=1.4,
        )
    )
    ax.text(x + width / 2, 0.53, title, ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    ax.text(x + width / 2, 0.35, body, ha="center", va="center", color=INK, fontsize=9, linespacing=1.35)
    return width


def main() -> None:
    correlations = pd.read_csv(SOURCE / "correlation_by_distance.csv")
    fits = pd.read_csv(SOURCE / "descriptive_model_fits.csv")
    selection = pd.read_csv(SOURCE / "model_selection_summary.csv")
    intervals = pd.read_csv(SOURCE / "parameter_confidence_intervals.csv")
    simulation = pd.read_csv(SOURCE / "simulation_correlation_by_distance.csv")

    real_curve = correlations[
        correlations.split.eq("calibration") & correlations.window.eq("post_0_10")
    ].sort_values("distance_bin")
    real_fit = fits[
        fits.split.eq("calibration")
        & fits.window.eq("post_0_10")
        & fits.model.eq("gaussian")
    ].iloc[0]
    sim_curve = simulation[simulation.window.eq("post_0_10")].sort_values("distance_bin")
    sim_fit = fits[
        fits.split.eq("v5_simulation")
        & fits.window.eq("post_0_10")
        & fits.model.eq("gaussian")
    ].iloc[0]

    fig = plt.figure(figsize=(16, 11.5), facecolor=BG)
    fig.text(0.04, 0.965, "Qubit間の距離依存Error Correlation", fontsize=26, fontweight="bold", color=INK, va="top")
    fig.text(
        0.04,
        0.925,
        "Google MAINの実0/1データから直接測定  |  event後 0–10 ms",
        fontsize=12,
        color=MUTED,
        va="top",
    )

    key = fig.add_axes([0.63, 0.912, 0.33, 0.062])
    key.set_axis_off()
    key.add_patch(
        FancyBboxPatch(
            (0, 0), 1, 1,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor="#E8F3FE", edgecolor="#B8D7F6", linewidth=1.2,
        )
    )
    key.text(0.04, 0.66, "結論", color=BLUE, fontsize=10, fontweight="bold", va="center")
    key.text(0.17, 0.66, "近いqubitほど一緒にerrorになりやすい", color=INK, fontsize=12.5, fontweight="bold", va="center")
    key.text(0.17, 0.27, "局所correlationの距離スケール ≈ 3.06 mm", color=MUTED, fontsize=10.5, va="center")

    flow = panel(fig, [0.04, 0.775, 0.92, 0.115], "01  数式をどう見つけたか", accent=CYAN)
    items = [
        ("① 0/1データ", "error=1\nno error=0", BLUE),
        ("② 全ペア", "26 qubit\n= 325 pairs", CYAN),
        ("③ 相関を計算", "偶然の同時errorを\n差し引く", GREEN),
        ("④ 距離で平均", "1, 1.4, 2, 3,\n4, 6 mm", ORANGE),
        ("⑤ 数式を比較", "constant / exp /\nGaussian / stretched", RED),
    ]
    xs = [0.025, 0.225, 0.425, 0.625, 0.825]
    for index, (x, (title, body, color)) in enumerate(zip(xs, items)):
        width = workflow_box(flow, x, title, body, color)
        if index < len(items) - 1:
            flow.add_patch(
                FancyArrowPatch(
                    (x + width + 0.005, 0.42),
                    (xs[index + 1] - 0.005, 0.42),
                    arrowstyle="-|>", mutation_scale=13, color="#95A5B8", linewidth=1.6,
                )
            )

    panel(fig, [0.04, 0.405, 0.57, 0.345], "02  実測結果：距離が増えると相関が弱くなる", "丸が実測値、薄い帯が記録bootstrap 95%区間、破線がGaussian fit", BLUE)
    ax = add_chart(fig, [0.085, 0.455, 0.49, 0.225])
    x = real_curve.distance_mean_mm.to_numpy()
    y = real_curve.pearson_correlation.to_numpy()
    ax.fill_between(x, real_curve.correlation_ci_low, real_curve.correlation_ci_high, color=BLUE, alpha=0.15, label="95%区間")
    ax.plot(x, y, "o", color=BLUE, ms=7, label="実MAIN")
    dense_x = np.linspace(0.8, 6.1, 250)
    theta = np.asarray([real_fit.offset, real_fit.amplitude, real_fit.correlation_length_mm])
    ax.plot(dense_x, curve_value("gaussian", dense_x, theta), "--", color=RED, lw=2, label="Gaussian fit")
    ax.annotate("近距離：強い", xy=(x[1], y[1]), xytext=(2.0, 0.137), arrowprops={"arrowstyle": "->", "color": ORANGE}, color=ORANGE, fontsize=10, fontweight="bold")
    ax.annotate("遠距離：弱い", xy=(x[-1], y[-1]), xytext=(4.45, 0.082), arrowprops={"arrowstyle": "->", "color": GREEN}, color=GREEN, fontsize=10, fontweight="bold")
    ax.set(xlabel="Qubitペアの距離 d (mm)", ylabel="Error correlation ρ(d)", xlim=(0.7, 6.2), ylim=(0.045, 0.145))
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    formula = panel(fig, [0.63, 0.405, 0.33, 0.345], "03  選ばれた近似式", accent=RED)
    formula.text(0.06, 0.75, r"$\rho(d)=0.0539+0.0611\,\exp[-0.5(d/3.06)^2]$", fontsize=15.5, color=INK, fontweight="bold")
    cards = [
        ("0.0539", "遠いqubitにも残る\ncommon-mode相関", BLUE),
        ("0.0611", "近距離で追加される\nlocal相関の強さ", ORANGE),
        ("3.06 mm", "local相関が弱くなる\n距離スケール L", GREEN),
    ]
    for i, (value, meaning, color) in enumerate(cards):
        y0 = 0.54 - i * 0.16
        formula.add_patch(FancyBboxPatch((0.06, y0), 0.88, 0.12, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor=color + "12", edgecolor=color + "70", linewidth=1))
        formula.text(0.10, y0 + 0.062, value, color=color, fontsize=14, fontweight="bold", va="center")
        formula.text(0.40, y0 + 0.062, meaning, color=INK, fontsize=9.5, va="center", linespacing=1.25)
    formula.text(0.06, 0.075, "Lの95%区間：2.62–3.59 mm", color=MUTED, fontsize=10)

    panel(fig, [0.04, 0.07, 0.285, 0.31], "04  どの形がよかったか", "低いRMSEほど、未使用calibration記録をよく予測", ORANGE)
    ax_m = add_chart(fig, [0.085, 0.12, 0.205, 0.19])
    order = selection.sort_values("mean_heldout_rmse", ascending=True)
    labels = {"constant": "一定", "exponential": "Exponential", "gaussian": "Gaussian", "stretched": "Stretched"}
    colors = [RED if m == "gaussian" else "#9AA8B8" for m in order.model]
    ax_m.barh(np.arange(len(order)), order.mean_heldout_rmse, color=colors)
    ax_m.set_yticks(np.arange(len(order)), [labels[m] for m in order.model])
    ax_m.invert_yaxis()
    ax_m.set_xlabel("Recording-group CV RMSE")
    ax_m.set_xlim(0, 0.036)
    for i, value in enumerate(order.mean_heldout_rmse):
        ax_m.text(value + 0.0005, i, f"{value:.4f}", va="center", fontsize=8.5, color=INK)

    panel(fig, [0.345, 0.07, 0.285, 0.31], "05  時間による変化", "距離スケールLは約3 mm、local相関の強さAは徐々に低下", GREEN)
    ax_t = fig.add_axes([0.37, 0.11, 0.235, 0.19])
    ax_t.axis("off")
    time_order = ["onset_0_0.5", "early_0.5_1.5", "mid_1.5_3", "recovery_3_5", "late_5_10"]
    time_labels = ["0–0.5", "0.5–1.5", "1.5–3", "3–5", "5–10"]
    time_fit = fits[(fits.split == "calibration") & (fits.model == "gaussian")].set_index("window")
    cell_text = []
    for label, window in zip(time_labels, time_order):
        row = time_fit.loc[window]
        cell_text.append([label, f"{row.amplitude:.3f}", f"{row.correlation_length_mm:.2f}"])
    table = ax_t.table(cellText=cell_text, colLabels=["時間 (ms)", "強さ A", "L (mm)"], loc="center", cellLoc="center", colLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor("#EAF6F0" if row == 0 else "white")
        cell.set_text_props(color=INK, weight="bold" if row == 0 else "normal")

    panel(fig, [0.65, 0.07, 0.31, 0.31], "06  実データとv5 simulation", "傾向は近いが、simulationの相関は少し遠くまで届く", CYAN)
    ax_s = add_chart(fig, [0.685, 0.155, 0.235, 0.145])
    ax_s.plot(real_curve.distance_mean_mm, real_curve.pearson_correlation, "o-", color=BLUE, label="実MAIN")
    ax_s.plot(sim_curve.distance_mean_mm, sim_curve.pearson_correlation, "s--", color="black", label="v5 simulation")
    ax_s.set(xlabel="距離 (mm)", ylabel="ρ(d)", xlim=(0.7, 6.2))
    ax_s.legend(frameon=False, fontsize=8)
    compare = fig.add_axes([0.67, 0.085, 0.27, 0.035])
    compare.axis("off")
    compare.text(
        0.5,
        0.5,
        f"L: 実 {real_fit.correlation_length_mm:.2f} mm  |  simulation {sim_fit.correlation_length_mm:.2f} mm   •   curve RMSE 0.0056",
        ha="center",
        va="center",
        color=INK,
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#EAF7F8", "edgecolor": "#B5E0E5"},
    )

    fig.text(
        0.04,
        0.025,
        "注意：これは最終0/1 errorの同期相関。内部Gaussian random fieldのCovarianceそのものではない。遠距離offsetにはevent strengthなどのcommon-mode効果も含まれる。",
        fontsize=9.2,
        color=MUTED,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, facecolor=BG)
    fig.savefig(OUTPUT.with_suffix(".svg"), facecolor=BG)
    plt.close(fig)
    print(f"saved {OUTPUT} and {OUTPUT.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
