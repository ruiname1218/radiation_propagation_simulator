#!/usr/bin/env python3
"""Create a one-page Japanese infographic for the current simulator."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from analyze_fast import COORDS


OUT = Path("infographic")
BG = "#071321"
PANEL = "#0E2135"
PANEL_2 = "#102A42"
TEXT = "#F3F7FB"
MUTED = "#AFC1D4"
CYAN = "#39C6E8"
BLUE = "#4589FF"
GREEN = "#40D39C"
YELLOW = "#F5C451"
ORANGE = "#FF8A55"
RED = "#FF647C"
GRID = "#28445F"


def rounded_panel(fig, xywh, title, accent=CYAN):
    x, y, w, h = xywh
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    patch = FancyBboxPatch(
        (0, 0), 1, 1,
        boxstyle="round,pad=0.014,rounding_size=0.035",
        facecolor=PANEL,
        edgecolor="#1C3A55",
        linewidth=1.4,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(patch)
    ax.text(0.035, 0.925, title, color=TEXT, fontsize=14, fontweight="bold", va="top")
    ax.plot([0.035, 0.19], [0.87, 0.87], color=accent, lw=3, solid_capstyle="round")
    return ax


def card(ax, x, y, w, h, title, body, color):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=PANEL_2,
        edgecolor=color,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x + 0.04 * w, y + 0.76 * h, title, color=color, fontsize=12, fontweight="bold", va="center")
    ax.text(x + 0.04 * w, y + 0.52 * h, body, color=TEXT, fontsize=9.3, va="top", linespacing=1.45)


def arrow(ax, start, end, color=CYAN, lw=2):
    ax.add_patch(
        FancyArrowPatch(
            start, end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=lw,
            color=color,
            shrinkA=5,
            shrinkB=5,
        )
    )


def chip(ax, x, y, text, color, width=None):
    if width is None:
        width = 0.055 + 0.012 * len(text)
    patch = FancyBboxPatch(
        (x, y), width, 0.085,
        boxstyle="round,pad=0.006,rounding_size=0.025",
        facecolor=color + "22",
        edgecolor=color,
        linewidth=1,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + 0.043, text, color=color, fontsize=8.5, ha="center", va="center")


def draw_data_architecture(fig):
    ax = rounded_panel(fig, [0.035, 0.635, 0.44, 0.255], "01  どの実データから作ったか")
    card(ax, 0.04, 0.18, 0.27, 0.58, "FAST", "3 events / 3 µs\n空間形状・wavefront\n見かけspeed", CYAN)
    card(ax, 0.365, 0.18, 0.27, 0.58, "MAIN calibration", "206 events / 58 runs\nbaseline・peak・decay\nrun/event間変動", GREEN)
    card(ax, 0.70, 0.18, 0.26, 0.58, "統合 v2", "潜在伝播と観測条件を分離\n個別map・qubit補正は\n保存しない", BLUE)
    arrow(ax, (0.31, 0.47), (0.70, 0.57), CYAN)
    arrow(ax, (0.635, 0.39), (0.70, 0.39), GREEN)
    ax.text(0.50, 0.08, "FAST空間層 ＋ MAIN観測階層", color=MUTED, fontsize=9.5, ha="center")


def draw_pipeline(fig):
    ax = rounded_panel(fig, [0.495, 0.635, 0.47, 0.255], "02  1イベントをどう生成するか", BLUE)
    xs = np.linspace(0.09, 0.91, 6)
    labels = [
        ("① 発生源", "epicenter\n1 / 2 source"),
        ("② 波面", "10–35 m/s\narrival jitter"),
        ("③ 空間", "lambda(t)\nbeta(t)"),
        ("④ 時間", "prompt・peak\ndecay"),
        ("⑤ 観測", "baseline\nsensitivity"),
        ("⑥ 出力", "0 / 1 error\n＋真値label"),
    ]
    colors = [ORANGE, CYAN, BLUE, YELLOW, GREEN, TEXT]
    for i, (x, (title, body), color) in enumerate(zip(xs, labels, colors)):
        ax.add_patch(Circle((x, 0.57), 0.055, facecolor=color + "25", edgecolor=color, lw=1.6))
        ax.text(x, 0.57, str(i + 1), color=color, fontsize=12, ha="center", va="center", fontweight="bold")
        ax.text(x, 0.39, title, color=TEXT, fontsize=9.5, ha="center", fontweight="bold")
        ax.text(x, 0.25, body, color=MUTED, fontsize=8.2, ha="center", va="top", linespacing=1.35)
        if i < len(xs) - 1:
            arrow(ax, (x + 0.06, 0.57), (xs[i + 1] - 0.06, 0.57), GRID, 1.5)


def draw_event_evolution(fig):
    panel = rounded_panel(fig, [0.035, 0.355, 0.57, 0.265], "03  時空間イベントのイメージ", ORANGE)
    panel.text(0.035, 0.80, "局所的なimpact → 約1 msで広がる → 約15–25 msで回復", color=MUTED, fontsize=9.5)
    times = [0.05, 0.5, 1.5, 15.0]
    labels = ["直後 0.05 ms", "拡大 0.5 ms", "peak 1.5 ms", "回復 15 ms"]
    centers = np.asarray([5.0, 6.0])
    for i, (time, label) in enumerate(zip(times, labels)):
        x0 = 0.045 + i * 0.235
        sub = fig.add_axes([0.035 + (x0 * 0.57), 0.355 + 0.035, 0.105, 0.155])
        distance = np.linalg.norm(COORDS - centers, axis=1)
        spread = 1 - np.exp(-time / 0.45)
        lam = 2.1 + 3.0 * spread
        beta = 2.2 + (1.15 - 2.2) * (1 - np.exp(-time / 4.0))
        amplitude = (0.65 + 0.35 * (1 - np.exp(-time / 0.2))) * np.exp(-max(time - 1.0, 0) / 18)
        value = amplitude * np.exp(-np.power(distance / lam, beta))
        sub.scatter(COORDS[:, 1], COORDS[:, 0], c=value, s=60, cmap="magma", vmin=0, vmax=1, edgecolor="#EAF2F8", lw=0.4)
        sub.scatter([centers[1]], [centers[0]], marker="x", s=50, color=CYAN, lw=2)
        sub.set_xlim(1.3, 9.7)
        sub.set_ylim(8.7, 1.3)
        sub.axis("off")
        panel.text(x0 + 0.09, 0.10, label, color=TEXT, fontsize=8.7, ha="center")
    panel.text(0.96, 0.72, "X = 真の epicenter", color=CYAN, fontsize=8.4, ha="right")


def draw_equation(fig):
    ax = rounded_panel(fig, [0.625, 0.355, 0.34, 0.265], "04  モデルの中身", YELLOW)
    ax.text(0.05, 0.79, "空間減衰", color=YELLOW, fontsize=10, fontweight="bold")
    ax.text(0.05, 0.69, "exp(−(distance / lambda(t)) ^ beta(t))", color=TEXT, fontsize=11, family="monospace")
    ax.text(0.05, 0.55, "最終エラー確率", color=GREEN, fontsize=10, fontweight="bold")
    ax.text(0.05, 0.45, "p = 1 − (1 − baseline) × (1 − event)", color=TEXT, fontsize=10.5, family="monospace")
    ax.text(0.05, 0.31, "error_bit ~ Bernoulli(p)", color=TEXT, fontsize=10.5, family="monospace")
    chip(ax, 0.05, 0.10, "lambda: 2–6.5 mm", BLUE, 0.25)
    chip(ax, 0.32, 0.10, "beta: 0.8–2.5", YELLOW, 0.22)
    chip(ax, 0.56, 0.10, "decay: 約15–18 ms", GREEN, 0.34)


def draw_validation(fig, validation, temporal):
    ax = rounded_panel(fig, [0.035, 0.055, 0.57, 0.265], "05  実データとの一致度（Google内部評価）", GREEN)
    old_spatial = validation.set_index("candidate").loc["frozen_fast"]
    new_spatial = validation.set_index("candidate").loc["unified_observation"]

    def temporal_row(model, feature_group):
        row = temporal[
            (temporal["split"] == "test")
            & (temporal["model"] == model)
            & (temporal["feature_group"] == feature_group)
        ]
        if len(row) != 1:
            raise RuntimeError(f"temporal result missing: {model}/{feature_group}")
        return row.iloc[0]

    old_shape = temporal_row("legacy_fast_profile", "normalized_shape")
    new_raw = temporal_row("hierarchical_main_profile", "raw")
    new_shape = temporal_row("hierarchical_main_profile", "normalized_shape")
    rmse_change = lambda old, new: 100 * (new / old - 1)
    labels = ["時間 raw\nMAIN test", "時間 shape\nMAIN test", "空間 map\nvalidation", "距離相関\nvalidation", "rise width\nFAST"]
    values = np.asarray([
        100 * new_raw["inside_95pct_fraction"],
        100 * new_shape["inside_95pct_fraction"],
        100 * new_spatial["map_shape_coverage"],
        100 * new_spatial["pairwise_structure_coverage"],
        100 * 10 / 15,
    ])
    colors = [GREEN, GREEN, BLUE, BLUE, YELLOW]
    y = np.arange(len(values))[::-1]
    chart = ax.inset_axes([0.05, 0.16, 0.58, 0.64])
    chart.barh(y, values, color=colors, height=0.55)
    chart.set_xlim(0, 105)
    chart.set_yticks(y, labels, color=TEXT, fontsize=8.5)
    chart.set_xticks([0, 50, 95], ["0", "50", "95%"], color=MUTED, fontsize=8)
    chart.axvline(95, color=RED, linestyle="--", lw=1.2)
    chart.grid(axis="x", color=GRID, alpha=0.7)
    chart.set_facecolor("none")
    for spine in chart.spines.values():
        spine.set_visible(False)
    for yi, value in zip(y, values):
        chart.text(min(value + 1.3, 102), yi, f"{value:.1f}%", color=TEXT, va="center", fontsize=8.5)
    ax.text(0.67, 0.76, "RMSEの変化", color=TEXT, fontsize=10.5, fontweight="bold")
    ax.text(0.67, 0.61, "時間shape", color=MUTED, fontsize=9)
    shape_change = rmse_change(old_shape["mean_nearest_rmse"], new_shape["mean_nearest_rmse"])
    ax.text(0.94, 0.61, f"{shape_change:+.1f}%", color=GREEN if shape_change < 0 else ORANGE, fontsize=10, ha="right", fontweight="bold")
    ax.text(0.67, 0.47, "pairwise空間", color=MUTED, fontsize=9)
    pair_change = rmse_change(old_spatial["pairwise_structure_nearest_rmse"], new_spatial["pairwise_structure_nearest_rmse"])
    ax.text(0.94, 0.47, f"{pair_change:+.1f}%", color=GREEN if pair_change < 0 else ORANGE, fontsize=10, ha="right", fontweight="bold")
    ax.text(0.67, 0.33, "個別map", color=MUTED, fontsize=9)
    map_change = rmse_change(old_spatial["map_shape_nearest_rmse"], new_spatial["map_shape_nearest_rmse"])
    ax.text(0.94, 0.33, f"{map_change:+.1f}%", color=GREEN if map_change < 0 else ORANGE, fontsize=10, ha="right", fontweight="bold")
    ax.text(0.67, 0.16, "注意: coverageは正解率ではなく\n実データを分布内に含む割合", color=YELLOW, fontsize=8.2, linespacing=1.45)


def draw_trust(fig):
    ax = rounded_panel(fig, [0.625, 0.055, 0.34, 0.265], "06  どこまで信頼できるか", RED)
    rows = [
        (GREEN, "使える", "GNN pretraining / stress-test\nbaseline・decay・粗い空間相関"),
        (YELLOW, "注意", "個別event map / epicenter\n見かけwavefront speed"),
        (RED, "未検証", "別device / 実phonon速度\nsyndrome / 微視的QP物理"),
    ]
    for i, (color, title, body) in enumerate(rows):
        y = 0.70 - i * 0.24
        ax.add_patch(Circle((0.08, y), 0.028, facecolor=color, edgecolor="none"))
        ax.text(0.14, y + 0.035, title, color=color, fontsize=10.5, fontweight="bold", va="center")
        ax.text(0.14, y - 0.012, body, color=TEXT, fontsize=8.7, va="top", linespacing=1.35)
    ax.text(0.05, 0.055, "現在地: 現実に似た大量生成は可能。実データの完全代替ではない。", color=MUTED, fontsize=8.5)


def main():
    matplotlib.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
        }
    )
    # Fail early if the expected latest profile/results are absent.
    profile = json.loads(Path("profiles/google_general_spatial_v2.json").read_text())
    validation = pd.read_csv("general_spatial_model_selection/validation_comparison.csv")
    temporal = pd.read_csv("main_model_comparison/fidelity_summary.csv")
    assert profile["calibration_provenance"]["selected_candidate"] == "unified_observation"
    assert "unified_observation" in validation.candidate.to_list()

    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.text(0.035, 0.965, "放射線伝播シミュレータ v2", color=TEXT, fontsize=27, fontweight="bold", va="top")
    fig.text(0.035, 0.928, "何をどう生成し、どこまで実データと一致しているか", color=MUTED, fontsize=13, va="top")
    fig.text(
        0.965,
        0.95,
        "現象論的・確率的モデル  |  Google 26 qubits",
        color=CYAN,
        fontsize=11,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=CYAN + "16", edgecolor=CYAN),
    )

    draw_data_architecture(fig)
    draw_pipeline(fig)
    draw_event_evolution(fig)
    draw_equation(fig)
    draw_validation(fig, validation, temporal)
    draw_trust(fig)
    fig.text(
        0.5,
        0.018,
        "重要: 微視的phonon輸送計算ではなく、測定されたqubit error responseを再現する生成モデル",
        color=MUTED,
        fontsize=9.5,
        ha="center",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "simulator_infographic_ja.png", dpi=180, facecolor=BG, bbox_inches="tight")
    svg = OUT / "simulator_infographic_ja.svg"
    fig.savefig(svg, facecolor=BG, bbox_inches="tight")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(OUT / "simulator_infographic_ja.png")
    print(OUT / "simulator_infographic_ja.svg")


if __name__ == "__main__":
    main()
