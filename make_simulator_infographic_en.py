#!/usr/bin/env python3
"""Create a detailed English infographic for the current simulator."""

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
BG = "#06111F"
PANEL = "#0D2135"
PANEL_2 = "#122B43"
TEXT = "#F4F8FC"
MUTED = "#ABC0D5"
CYAN = "#38C7E8"
BLUE = "#4A8DFF"
GREEN = "#43D5A2"
YELLOW = "#F7C753"
ORANGE = "#FF8D59"
RED = "#FF647D"
GRID = "#294965"


def panel(fig, xywh, title, accent=CYAN, title_size=13.3):
    x, y, w, h = xywh
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.012,rounding_size=0.030",
            facecolor=PANEL,
            edgecolor="#1D3C58",
            linewidth=1.35,
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    ax.text(0.032, 0.93, title, color=TEXT, fontsize=title_size, fontweight="bold", va="top")
    ax.plot([0.032, 0.20], [0.865, 0.865], color=accent, lw=3, solid_capstyle="round")
    return ax


def box(ax, x, y, w, h, title, body, color, title_size=10.0, body_size=8.3):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.010,rounding_size=0.025",
            facecolor=PANEL_2,
            edgecolor=color,
            linewidth=1.15,
        )
    )
    ax.text(x + 0.045 * w, y + h - 0.14 * h, title, color=color, fontsize=title_size, fontweight="bold", va="top")
    ax.text(
        x + 0.045 * w,
        y + h - 0.34 * h,
        body,
        color=TEXT,
        fontsize=body_size,
        va="top",
        linespacing=1.38,
    )


def arrow(ax, start, end, color=CYAN, lw=1.7):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
        )
    )


def pill(ax, x, y, w, text, color, size=8.1):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            0.075,
            boxstyle="round,pad=0.005,rounding_size=0.022",
            facecolor=color + "22",
            edgecolor=color,
            linewidth=0.95,
        )
    )
    ax.text(x + w / 2, y + 0.0375, text, color=color, fontsize=size, ha="center", va="center")


def load_metrics():
    profile = json.loads(Path("profiles/google_general_spatial_v2.json").read_text())
    spatial = pd.read_csv("general_spatial_model_selection/validation_comparison.csv").set_index("candidate")
    temporal = pd.read_csv("main_model_comparison/fidelity_summary.csv")
    scalars = pd.read_csv("main_model_comparison/scalar_comparison.csv")

    assert profile["calibration_provenance"]["selected_candidate"] == "unified_observation"
    assert "unified_observation" in spatial.index

    def temporal_row(model, feature):
        row = temporal[
            (temporal["split"] == "test")
            & (temporal["model"] == model)
            & (temporal["feature_group"] == feature)
        ]
        if len(row) != 1:
            raise RuntimeError(f"Expected one temporal result for {model}/{feature}")
        return row.iloc[0]

    return {
        "profile": profile,
        "spatial_old": spatial.loc["frozen_fast"],
        "spatial_new": spatial.loc["unified_observation"],
        "temporal_old_raw": temporal_row("legacy_fast_profile", "raw"),
        "temporal_new_raw": temporal_row("hierarchical_main_profile", "raw"),
        "temporal_old_shape": temporal_row("legacy_fast_profile", "normalized_shape"),
        "temporal_new_shape": temporal_row("hierarchical_main_profile", "normalized_shape"),
        "scalars": scalars,
    }


def draw_identity(fig):
    ax = panel(fig, [0.025, 0.715, 0.292, 0.202], "01  What the model is", CYAN)
    ax.text(0.04, 0.77, "PHENOMENOLOGICAL + STOCHASTIC", color=CYAN, fontsize=10.6, fontweight="bold")
    ax.text(
        0.04,
        0.65,
        "It generates measured qubit-error responses to a\n"
        "radiation-like disturbance—not microscopic phonon\n"
        "or quasiparticle transport.",
        color=TEXT,
        fontsize=8.9,
        va="top",
        linespacing=1.42,
    )
    stages = [(0.12, "latent\nevent", ORANGE), (0.50, "device\nresponse", BLUE), (0.88, "0/1 error\nbits", GREEN)]
    for x, label, color in stages:
        ax.add_patch(Circle((x, 0.30), 0.073, facecolor=color + "25", edgecolor=color, lw=1.4))
        ax.text(x, 0.30, label, color=TEXT, fontsize=8.0, ha="center", va="center", fontweight="bold")
    arrow(ax, (0.20, 0.30), (0.42, 0.30), GRID)
    arrow(ax, (0.58, 0.30), (0.80, 0.30), GRID)
    ax.text(
        0.04,
        0.085,
        "Apparent front speed = expansion of the measured response,\nnot a direct phonon group velocity.",
        color=YELLOW,
        fontsize=7.7,
        va="center",
        linespacing=1.35,
    )


def draw_data(fig):
    ax = panel(fig, [0.330, 0.715, 0.352, 0.202], "02  Evidence used to build v2", GREEN)
    box(
        ax,
        0.035,
        0.48,
        0.43,
        0.28,
        "FAST",
        "3 events | 3 us | 26 coordinates\nSpatial shape, front, apparent speed",
        CYAN,
        9.2,
        7.4,
    )
    box(
        ax,
        0.035,
        0.16,
        0.43,
        0.28,
        "MAIN",
        "315 events | 91 recordings\n206 calibration / 56 validation / 53 test",
        GREEN,
        9.2,
        7.4,
    )
    box(
        ax,
        0.585,
        0.16,
        0.38,
        0.60,
        "UNIFIED v2",
        "FAST latent spatial layer\n+ MAIN baseline / peak / decay\n+ run-to-run variability\n\nNo event map, epicenter, or\nper-qubit correction is memorized.",
        BLUE,
        9.8,
        7.7,
    )
    arrow(ax, (0.465, 0.62), (0.585, 0.62), CYAN)
    arrow(ax, (0.465, 0.30), (0.585, 0.30), GREEN)
    ax.text(0.50, 0.075, "60 s recordings remain intact across splits", color=MUTED, fontsize=7.8, ha="center")


def draw_axes(fig):
    ax = panel(fig, [0.695, 0.715, 0.280, 0.202], "03  Five controllable axes", ORANGE)
    rows = [
        ("1", "SHAPE", "beta(t), circular/elliptical, orientation", ORANGE),
        ("2", "SPEED", "ballistic speed or diffusion coefficient", CYAN),
        ("3", "RANGE", "lambda(t), maximum distance, cutoff", BLUE),
        ("4", "EPICENTER", "continuous inside / edge / outside location", YELLOW),
        ("5", "STRENGTH", "prompt, rise, peak, decay and recovery", GREEN),
    ]
    for i, (n, title, desc, color) in enumerate(rows):
        y = 0.75 - i * 0.135
        ax.add_patch(Circle((0.075, y), 0.035, facecolor=color + "25", edgecolor=color, lw=1.1))
        ax.text(0.075, y, n, color=color, fontsize=8.2, ha="center", va="center", fontweight="bold")
        ax.text(0.135, y + 0.017, title, color=color, fontsize=8.6, fontweight="bold", va="center")
        ax.text(0.37, y + 0.017, desc, color=TEXT, fontsize=7.35, va="center")
    ax.text(0.045, 0.055, "+ 1/2 sources, boundary reflection, sensitivity, drift, missing qubits", color=MUTED, fontsize=7.35)


def draw_pipeline(fig):
    ax = panel(fig, [0.025, 0.475, 0.490, 0.218], "04  How one event is generated", BLUE)
    xs = np.linspace(0.07, 0.93, 7)
    labels = [
        ("RUN", "sample shared\nbaseline state"),
        ("SOURCE", "epicenter +\n1 or 2 sources"),
        ("FRONT", "arrival field +\nreflection/jitter"),
        ("SPACE", "lambda(t), beta(t),\nellipticity"),
        ("TIME", "prompt + rise\n+ decay"),
        ("OBSERVE", "sensitivity +\nbaseline"),
        ("SAMPLE", "Bernoulli bits\n+ truth labels"),
    ]
    colors = [GREEN, ORANGE, CYAN, BLUE, YELLOW, GREEN, TEXT]
    for i, (x, (title, body), color) in enumerate(zip(xs, labels, colors)):
        ax.add_patch(Circle((x, 0.58), 0.048, facecolor=color + "25", edgecolor=color, lw=1.35))
        ax.text(x, 0.58, str(i + 1), color=color, fontsize=9.3, ha="center", va="center", fontweight="bold")
        ax.text(x, 0.405, title, color=color, fontsize=7.7, ha="center", fontweight="bold")
        ax.text(x, 0.285, body, color=TEXT, fontsize=6.9, ha="center", va="top", linespacing=1.32)
        if i < 6:
            arrow(ax, (x + 0.05, 0.58), (xs[i + 1] - 0.05, 0.58), GRID, 1.35)
    ax.text(
        0.035,
        0.075,
        "Hierarchical draws preserve population variability: recording -> event -> qubit -> time sample.",
        color=MUTED,
        fontsize=8.0,
    )


def draw_math(fig):
    ax = panel(fig, [0.530, 0.475, 0.445, 0.218], "05  Mathematical core", YELLOW)
    ax.text(0.04, 0.77, "Event probability at qubit q and time t", color=YELLOW, fontsize=9.1, fontweight="bold")
    ax.text(
        0.04,
        0.655,
        "p_event(q,t) = A(t) W(q,t) exp[-(d_ell / lambda(t)) ^ beta(t)]",
        color=TEXT,
        fontsize=9.1,
        family="monospace",
    )
    ax.text(0.217, 0.565, "x cutoff(d) x sensitivity(q) x exp[residual(q,t)]", color=TEXT, fontsize=8.6, family="monospace")
    ax.text(0.04, 0.43, "Observation layer", color=GREEN, fontsize=9.1, fontweight="bold")
    ax.text(0.04, 0.33, "p_error = 1 - (1 - baseline) (1 - p_event)", color=TEXT, fontsize=9.1, family="monospace")
    ax.text(0.04, 0.235, "error_bit(q,t) ~ Bernoulli(p_error)", color=TEXT, fontsize=9.1, family="monospace")
    pill(ax, 0.04, 0.075, 0.17, "speed 10-35 m/s", CYAN, 7.7)
    pill(ax, 0.225, 0.075, 0.17, "front 3-60 us", ORANGE, 7.7)
    pill(ax, 0.410, 0.075, 0.18, "lambda 2-6.5 mm", BLUE, 7.7)
    pill(ax, 0.605, 0.075, 0.15, "beta 0.8-2.5", YELLOW, 7.7)
    pill(ax, 0.770, 0.075, 0.19, "jitter 15-120 us", GREEN, 7.7)


def draw_evolution(fig):
    ax = panel(fig, [0.025, 0.224, 0.455, 0.229], "06  Example spatiotemporal event", ORANGE)
    ax.text(0.035, 0.80, "Localized impact -> fast expansion -> peak response -> slow recovery", color=MUTED, fontsize=8.4)
    times = [0.05, 0.5, 1.5, 15.0]
    labels = ["0.05 ms | prompt", "0.5 ms | expanding", "1.5 ms | peak", "15 ms | recovery"]
    centers = np.asarray([5.0, 6.0])
    for i, (time, label) in enumerate(zip(times, labels)):
        sub = fig.add_axes([0.041 + i * 0.1015, 0.252, 0.088, 0.125])
        distance = np.linalg.norm(COORDS - centers, axis=1)
        spread = 1 - np.exp(-time / 0.45)
        lam = 2.1 + 3.0 * spread
        beta = 2.2 + (1.15 - 2.2) * (1 - np.exp(-time / 4.0))
        amplitude = (0.65 + 0.35 * (1 - np.exp(-time / 0.2))) * np.exp(-max(time - 1.0, 0) / 18)
        value = amplitude * np.exp(-np.power(distance / lam, beta))
        sub.scatter(
            COORDS[:, 1],
            COORDS[:, 0],
            c=value,
            s=48,
            cmap="magma",
            vmin=0,
            vmax=1,
            edgecolor="#EAF2F8",
            lw=0.35,
        )
        sub.scatter([centers[1]], [centers[0]], marker="x", s=42, color=CYAN, lw=1.8)
        sub.set_xlim(1.3, 9.7)
        sub.set_ylim(8.7, 1.3)
        sub.axis("off")
        ax.text(0.13 + i * 0.223, 0.105, label, color=TEXT, fontsize=7.2, ha="center")
    ax.text(0.965, 0.765, "x = true epicenter", color=CYAN, fontsize=7.5, ha="right")
    ax.text(
        0.035,
        0.035,
        "Colors show event-induced error probability; final observations remain stochastic 0/1 samples.",
        color=MUTED,
        fontsize=7.4,
    )


def metric_pair(ax, y, name, old, new, change, good=True):
    ax.text(0.035, y, name, color=TEXT, fontsize=7.9, va="center")
    ax.text(0.52, y, old, color=MUTED, fontsize=7.8, ha="right", va="center")
    ax.text(0.73, y, new, color=TEXT, fontsize=7.8, ha="right", va="center", fontweight="bold")
    ax.text(0.96, y, change, color=GREEN if good else ORANGE, fontsize=7.8, ha="right", va="center", fontweight="bold")


def draw_validation(fig, m):
    ax = panel(fig, [0.495, 0.224, 0.480, 0.229], "07  Agreement with real Google data", GREEN)
    old_raw = m["temporal_old_raw"]
    new_raw = m["temporal_new_raw"]
    old_shape = m["temporal_old_shape"]
    new_shape = m["temporal_new_shape"]
    old_spatial = m["spatial_old"]
    new_spatial = m["spatial_new"]

    pct = lambda row: f'{100 * row["inside_95pct_fraction"]:.1f}%'
    rmse_change = lambda old, new: 100 * (new / old - 1)

    ax.text(0.035, 0.79, "TEMPORAL | held-out MAIN test (n=53)", color=GREEN, fontsize=8.7, fontweight="bold")
    ax.text(0.52, 0.79, "old", color=MUTED, fontsize=7.4, ha="right")
    ax.text(0.73, 0.79, "v2", color=MUTED, fontsize=7.4, ha="right")
    ax.text(0.96, 0.79, "change", color=MUTED, fontsize=7.4, ha="right")
    metric_pair(
        ax,
        0.705,
        "Raw curve coverage",
        pct(old_raw),
        pct(new_raw),
        f'{100 * (new_raw["inside_95pct_fraction"] - old_raw["inside_95pct_fraction"]):+.1f} pp',
    )
    metric_pair(
        ax,
        0.625,
        "Raw nearest RMSE",
        f'{old_raw["mean_nearest_rmse"]:.4f}',
        f'{new_raw["mean_nearest_rmse"]:.4f}',
        f'{rmse_change(old_raw["mean_nearest_rmse"], new_raw["mean_nearest_rmse"]):+.1f}%',
        False,
    )
    metric_pair(
        ax,
        0.545,
        "Normalized-shape coverage",
        pct(old_shape),
        pct(new_shape),
        f'{100 * (new_shape["inside_95pct_fraction"] - old_shape["inside_95pct_fraction"]):+.1f} pp',
    )
    metric_pair(
        ax,
        0.465,
        "Normalized-shape RMSE",
        f'{old_shape["mean_nearest_rmse"]:.4f}',
        f'{new_shape["mean_nearest_rmse"]:.4f}',
        f'{rmse_change(old_shape["mean_nearest_rmse"], new_shape["mean_nearest_rmse"]):+.1f}%',
    )

    ax.plot([0.035, 0.965], [0.405, 0.405], color=GRID, lw=1)
    ax.text(0.035, 0.345, "SPATIAL | separate MAIN validation (n=56)", color=BLUE, fontsize=8.7, fontweight="bold")
    metric_pair(
        ax,
        0.270,
        "Map coverage",
        f'{100 * old_spatial["map_shape_coverage"]:.1f}%',
        f'{100 * new_spatial["map_shape_coverage"]:.1f}%',
        f'{100 * (new_spatial["map_shape_coverage"] - old_spatial["map_shape_coverage"]):+.1f} pp',
    )
    metric_pair(
        ax,
        0.195,
        "Map nearest RMSE",
        f'{old_spatial["map_shape_nearest_rmse"]:.5f}',
        f'{new_spatial["map_shape_nearest_rmse"]:.5f}',
        f'{rmse_change(old_spatial["map_shape_nearest_rmse"], new_spatial["map_shape_nearest_rmse"]):+.1f}%',
        False,
    )
    pair_change = rmse_change(
        old_spatial["pairwise_structure_nearest_rmse"],
        new_spatial["pairwise_structure_nearest_rmse"],
    )
    metric_pair(
        ax,
        0.120,
        "Pairwise coverage / RMSE",
        f'{100 * old_spatial["pairwise_structure_coverage"]:.0f}% / {old_spatial["pairwise_structure_nearest_rmse"]:.6f}',
        f'{100 * new_spatial["pairwise_structure_coverage"]:.0f}% / {new_spatial["pairwise_structure_nearest_rmse"]:.6f}',
        f'{pair_change:+.1f}%',
    )
    ax.text(
        0.035,
        0.050,
        "FAST LOEO: arrival shape + apparent speed 15/15; rise width 10/15 (3 real events x 5 seeds).",
        color=YELLOW,
        fontsize=7.2,
    )


def draw_validation_protocol(fig):
    ax = panel(fig, [0.025, 0.035, 0.300, 0.166], "08  Validation protocol", CYAN, 12.5)
    rows = [
        (GREEN, "Grouped split", "events from one 60 s recording never cross folds"),
        (BLUE, "Model selection", "206 calibration events; 5-fold CV; 9 candidates"),
        (YELLOW, "Stability", "3 common random seeds x 256 simulations"),
        (ORANGE, "Complexity control", "one-standard-error rule chose the simplest model"),
        (RED, "Blindness caveat", "validation was inspected; future/new-device data are needed"),
    ]
    for i, (color, title, body) in enumerate(rows):
        y = 0.73 - i * 0.135
        ax.add_patch(Circle((0.058, y), 0.018, facecolor=color, edgecolor="none"))
        ax.text(0.095, y + 0.017, title, color=color, fontsize=7.7, fontweight="bold", va="center")
        ax.text(0.33, y + 0.017, body, color=TEXT, fontsize=6.85, va="center")
    ax.text(0.04, 0.045, "Coverage = fraction inside the simulated 95% region; it is not prediction accuracy.", color=MUTED, fontsize=7.1)


def draw_outputs(fig):
    ax = panel(fig, [0.340, 0.035, 0.295, 0.166], "09  What it produces", BLUE, 12.5)
    box(
        ax,
        0.035,
        0.17,
        0.44,
        0.56,
        "GNN-READY TENSORS",
        "observations: uint8[event,time,qubit]\ntime_ms + coordinates + baselines\nconfigurable event count and random seed",
        BLUE,
        8.3,
        7.2,
    )
    box(
        ax,
        0.515,
        0.17,
        0.45,
        0.56,
        "GROUND TRUTH + AUDIT",
        "epicenter, speed, source count, shape\ntrue_parameters.csv + recovery metrics\nresolved_config.json for reproducibility",
        GREEN,
        8.3,
        7.2,
    )
    ax.text(0.04, 0.065, "Best current uses: pretraining, stress tests, ablations, estimator benchmarking.", color=MUTED, fontsize=7.25)


def draw_trust(fig):
    ax = panel(fig, [0.650, 0.035, 0.325, 0.166], "10  How far the evidence supports it", RED, 12.5)
    rows = [
        (GREEN, "SUPPORTED", "Google temporal distributions; coarse/pairwise spatial structure"),
        (YELLOW, "USE WITH CAUTION", "single-event maps, epicenters, rise width, apparent speed"),
        (RED, "NOT YET VALIDATED", "another chip, absolute phonon speed, syndrome data, microscopic physics"),
    ]
    for i, (color, title, body) in enumerate(rows):
        y = 0.70 - i * 0.205
        ax.add_patch(Circle((0.06, y), 0.023, facecolor=color, edgecolor="none"))
        ax.text(0.105, y + 0.026, title, color=color, fontsize=8.2, fontweight="bold", va="center")
        ax.text(0.105, y - 0.015, body, color=TEXT, fontsize=7.1, va="top")
    ax.text(
        0.035,
        0.045,
        "Bottom line: useful as a controlled generator—not a substitute for new real-device measurements.",
        color=MUTED,
        fontsize=7.15,
    )


def main():
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
        }
    )
    metrics = load_metrics()

    fig = plt.figure(figsize=(18, 12), facecolor=BG)
    fig.text(0.025, 0.975, "Radiation-Propagation Simulator v2", color=TEXT, fontsize=29, fontweight="bold", va="top")
    fig.text(
        0.025,
        0.940,
        "Architecture, generated data, calibration evidence, fidelity results, and current limits",
        color=MUTED,
        fontsize=13.5,
        va="top",
    )
    fig.text(
        0.975,
        0.958,
        "GOOGLE 26-QUBIT PROFILE  |  UNIFIED v2",
        color=CYAN,
        fontsize=10.5,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.50", facecolor=CYAN + "16", edgecolor=CYAN),
    )

    draw_identity(fig)
    draw_data(fig)
    draw_axes(fig)
    draw_pipeline(fig)
    draw_math(fig)
    draw_evolution(fig)
    draw_validation(fig, metrics)
    draw_validation_protocol(fig)
    draw_outputs(fig)
    draw_trust(fig)

    fig.text(
        0.5,
        0.009,
        "Interpretation rule: match the simulator to the intended task and evidence level; fidelity is multidimensional, not one accuracy score.",
        color=MUTED,
        fontsize=8.7,
        ha="center",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "simulator_infographic_en_detailed.png"
    svg = OUT / "simulator_infographic_en_detailed.svg"
    fig.savefig(png, dpi=190, facecolor=BG, bbox_inches="tight")
    fig.savefig(svg, facecolor=BG, bbox_inches="tight")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(png)
    print(svg)


if __name__ == "__main__":
    main()
