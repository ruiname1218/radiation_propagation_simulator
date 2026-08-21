#!/usr/bin/env python3
"""Create the standalone English technical infographic for the final model."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from make_final_model_technical_infographic_ja import (
    BG,
    BLUE,
    CYAN,
    GREEN,
    GRID,
    MUTED,
    ORANGE,
    OUT,
    PURPLE,
    RED,
    TEXT,
    YELLOW,
    arrow,
    bullet,
    load_evidence,
    make_panel,
    rounded_box,
)


def draw_background(fig):
    ax = make_panel(fig, [0.025, 0.815, 0.463, 0.132], "01  Background and modeling target", CYAN)
    labels = [
        (0.10, "radiation\nimpact", ORANGE),
        (0.34, "substrate\nexcitation", YELLOW),
        (0.58, "qubit\nresponse", BLUE),
        (0.82, "correlated\n0/1 errors", GREEN),
    ]
    for i, (x, label, color) in enumerate(labels):
        ax.add_patch(Circle((x, 0.66), 0.062, facecolor=color + "25", edgecolor=color, lw=1.4))
        ax.text(x, 0.66, label, color=TEXT, fontsize=8.0, ha="center", va="center", fontweight="bold")
        if i < len(labels) - 1:
            arrow(ax, (x + 0.065, 0.66), (labels[i + 1][0] - 0.065, 0.66), GRID, 1.4)
    ax.text(
        0.045,
        0.43,
        "Goal: reproduce the measured spatiotemporal qubit-error response—not solve microscopic\n"
        "phonon transport—and generate data for GNNs, epicenter estimators, and stress tests.",
        color=TEXT,
        fontsize=8.6,
        va="top",
        linespacing=1.45,
    )
    ax.text(0.045, 0.205, "Why use a stretched exponential?", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(
        0.045,
        0.105,
        "K(r)=exp[-(r/lambda)^beta]  |  beta=2: Gaussian  /  beta=1: exponential  /  beta<1: heavy tail",
        color=TEXT,
        fontsize=8.5,
        family="monospace",
    )
    ax.text(
        0.045,
        0.035,
        "It fits the observed profile more flexibly than a Gaussian or one fixed paper model; it remains phenomenological.",
        color=MUTED,
        fontsize=7.7,
    )


def draw_data_basis(fig):
    ax = make_panel(fig, [0.512, 0.815, 0.463, 0.132], "02  Real-data basis of the final model", GREEN)
    rounded_box(
        ax,
        0.035,
        0.62,
        0.43,
        0.21,
        "FAST spatial + wavefront layer",
        "3 events / 3 us / 26 coordinates\nshape, lambda, beta, wavefront, speed, rise width",
        CYAN,
        8.8,
        7.0,
    )
    rounded_box(
        ax,
        0.035,
        0.37,
        0.43,
        0.21,
        "MAIN observation hierarchy",
        "315 events / 91 recordings\n206 calibration / 56 validation / 53 temporal test",
        GREEN,
        8.8,
        7.0,
    )
    rounded_box(
        ax,
        0.59,
        0.37,
        0.375,
        0.46,
        "UNIFIED v2",
        "FAST latent propagation\n+ MAIN observation hierarchy\n\nNo event map, epicenter, or\nper-qubit correction is memorized.",
        BLUE,
        9.3,
        7.3,
    )
    arrow(ax, (0.465, 0.72), (0.59, 0.72), CYAN)
    arrow(ax, (0.465, 0.47), (0.59, 0.47), GREEN)
    bullet(ax, 0.255, GREEN, "Leakage control", "group split by intact 60 s recording", body_x=0.31, size=7.7)
    bullet(ax, 0.16, BLUE, "Model selection", "calibration-only 5-fold CV, 9 candidates, 3 seeds", body_x=0.31, size=7.7)
    bullet(ax, 0.065, YELLOW, "Simplicity", "one-standard-error rule selects lowest complexity", body_x=0.31, size=7.7)


def draw_graph(fig):
    ax = make_panel(fig, [0.025, 0.685, 0.950, 0.112], "03  Probabilistic generative graph of the final model", BLUE)
    xs = np.linspace(0.055, 0.945, 9)
    stages = [
        ("RUN", "baseline state\nevents/run", GREEN),
        ("EVENT", "strength/recovery\nshape/range", ORANGE),
        ("SOURCE", "1/2 epicenters\nboundary images", YELLOW),
        ("ARRIVAL", "d/v + jitter\nsharp front", CYAN),
        ("KERNEL", "lambda(t)\nbeta(t)", BLUE),
        ("RESIDUAL", "spatial GP\ntime correlation", PURPLE),
        ("OBSERVE", "baseline\nsensitivity", GREEN),
        ("SCALE", "match target\npeak distribution", YELLOW),
        ("OUTPUT", "error / syndrome\n+ truth labels", TEXT),
    ]
    for i, (x, (title, body, color)) in enumerate(zip(xs, stages)):
        ax.add_patch(Circle((x, 0.59), 0.033, facecolor=color + "25", edgecolor=color, lw=1.3))
        ax.text(x, 0.59, str(i + 1), color=color, fontsize=8.5, fontweight="bold", ha="center", va="center")
        ax.text(x, 0.42, title, color=color, fontsize=7.4, fontweight="bold", ha="center")
        ax.text(x, 0.245, body, color=TEXT, fontsize=6.8, ha="center", va="top", linespacing=1.3)
        if i < len(xs) - 1:
            arrow(ax, (x + 0.037, 0.59), (xs[i + 1] - 0.037, 0.59), GRID, 1.25)
    ax.text(0.03, 0.075, "LATENT PROPAGATION (FAST)", color=CYAN, fontsize=8.0, fontweight="bold")
    ax.plot([0.18, 0.64], [0.085, 0.085], color=CYAN, lw=2.3)
    ax.text(0.675, 0.075, "OBSERVATION HIERARCHY (MAIN)", color=GREEN, fontsize=8.0, fontweight="bold")
    ax.plot([0.87, 0.965], [0.085, 0.085], color=GREEN, lw=2.3)


def draw_spatial_math(fig, ev):
    cfg = ev["config"]
    ax = make_panel(fig, [0.025, 0.515, 0.463, 0.152], "04  Spatial shape, multiple sources, boundaries", ORANGE)
    ax.text(0.04, 0.81, "Elliptical distance (area-preserving transform)", color=ORANGE, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "d_ell = sqrt[(u/sqrt(a))^2 + (v*sqrt(a))^2]", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.635, "Time-varying stretched-exponential kernel", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.56, "K_q(t) = exp[-(d_ell,q / lambda(t)) ^ beta(t)]", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.465, "lambda(t) = lambda0 + (lambdaMax-lambda0)[1-exp(-t/tSpread)]", color=TEXT, fontsize=7.9, family="monospace")
    ax.text(0.04, 0.39, "beta(t)   = beta0 + (betaLate-beta0)[1-exp(-t/tBeta)]", color=TEXT, fontsize=7.9, family="monospace")
    ax.text(0.04, 0.29, "Distance cutoff and source union", color=BLUE, fontsize=9.0, fontweight="bold")
    ax.text(0.04, 0.215, "C(d)=sigmoid[(dMax-d)/wCut]", color=TEXT, fontsize=8.1, family="monospace")
    ax.text(0.04, 0.145, "S_q(t)=1-Product_k[1-w_k W_k K_k C_k]", color=TEXT, fontsize=8.1, family="monospace")
    ax.text(
        0.04,
        0.070,
        "One/two sources plus four-edge image sources.\nReflection is a boundary-effect proxy, not an exact solution.",
        color=MUTED,
        fontsize=6.7,
        va="center",
        linespacing=1.3,
    )

    chart = ax.inset_axes([0.61, 0.22, 0.35, 0.58])
    r = np.linspace(0, 9, 200)
    for beta, color in [(0.8, PURPLE), (1.0, CYAN), (2.0, ORANGE)]:
        chart.plot(r, np.exp(-np.power(r / 3.5, beta)), color=color, lw=2, label=f"beta={beta:g}")
    chart.set(xlim=(0, 9), ylim=(0, 1.02))
    chart.set_xlabel("distance [mm]", color=MUTED, fontsize=7)
    chart.set_ylabel("relative effect", color=MUTED, fontsize=7)
    chart.tick_params(labelsize=6.5, colors=MUTED)
    chart.grid(color=GRID, alpha=0.55)
    chart.set_facecolor("none")
    for spine in chart.spines.values():
        spine.set_color(GRID)
    chart.legend(frameon=False, fontsize=6.5, labelcolor=TEXT, loc="upper right")
    rng = cfg["range"]
    ax.text(
        0.60,
        0.045,
        f"final profile: lambda={rng['initial_lambda_mm'][0]:g}-{rng['maximum_lambda_mm'][1]:g} mm | "
        f"beta={cfg['shape']['late_beta'][0]:g}-{cfg['shape']['initial_beta'][1]:g}",
        color=MUTED,
        fontsize=7.2,
    )


def draw_time_math(fig, ev):
    cfg = ev["config"]
    ax = make_panel(fig, [0.512, 0.515, 0.463, 0.152], "05  Wavefront, temporal amplitude, apparent speed", CYAN)
    ax.text(0.04, 0.81, "Arrival time and sharp wavefront", color=CYAN, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "tArrival_q = d_ell,q / v + delta_q", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.66, "W_q(t) = sigmoid[(t - tArrival_q) / wFront]", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.56, "Prompt + slow rise + decay", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.485, "R(t)=rho+(1-rho) min{[1-exp(-t/tRise)]/[1-exp(-tPeak/tRise)],1}", color=TEXT, fontsize=7.4, family="monospace")
    ax.text(0.04, 0.41, "A(t)=Amax R(t) exp[-max(t-tPeak,0)/tDecay]", color=TEXT, fontsize=8.2, family="monospace")
    ax.text(
        0.04,
        0.315,
        "Important: v is the expansion speed of measured error response,\nnot phonon group velocity.",
        color=YELLOW,
        fontsize=7.1,
        va="top",
        linespacing=1.3,
    )

    chart = ax.inset_axes([0.61, 0.22, 0.35, 0.58])
    t = np.linspace(-0.2, 30, 500)
    positive = np.maximum(t, 0)
    rho, rise_t, peak_t, decay_t = 0.84, 0.08, 1.0, 16.0
    slow = 1 - np.exp(-positive / rise_t)
    rise = rho + (1 - rho) * np.minimum(slow / (1 - np.exp(-peak_t / rise_t)), 1)
    amp = rise * np.exp(-np.maximum(positive - peak_t, 0) / decay_t)
    amp[t < 0] = 0
    chart.plot(t, amp, color=YELLOW, lw=2.3)
    chart.axvline(0, color=CYAN, ls="--", lw=1)
    chart.axvline(peak_t, color=ORANGE, ls=":", lw=1)
    chart.fill_between(t, 0, amp, color=YELLOW, alpha=0.12)
    chart.set(xlim=(-0.2, 30), ylim=(0, 1.05))
    chart.set_xlabel("time after event [ms]", color=MUTED, fontsize=7)
    chart.set_ylabel("A(t) / Amax", color=MUTED, fontsize=7)
    chart.tick_params(labelsize=6.5, colors=MUTED)
    chart.grid(color=GRID, alpha=0.55)
    chart.set_facecolor("none")
    for spine in chart.spines.values():
        spine.set_color(GRID)
    p = cfg["propagation"]
    ax.text(
        0.60,
        0.045,
        f"selected profile: ballistic only | v={p['ballistic_speed_m_per_s'][0]:g}-{p['ballistic_speed_m_per_s'][1]:g} m/s | "
        f"front={1000*p['front_width_ms'][0]:g}-{1000*p['front_width_ms'][1]:g} us",
        color=MUTED,
        fontsize=7.1,
    )


def draw_hierarchy(fig, ev):
    p = ev["profile"]
    run = p["run_hierarchy"]
    temp = p["temporal_population"]
    mu = temp["joint_transformed_mean"]
    cov = temp["joint_transformed_covariance"]
    ax = make_panel(fig, [0.025, 0.345, 0.463, 0.152], "06  MAIN-derived run/event temporal hierarchy", GREEN)
    ax.text(0.04, 0.81, "Recording-level baseline state", color=GREEN, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "B_run ~ Normal(muB, sigmaRun^2)", color=TEXT, fontsize=8.5, family="monospace")
    ax.text(0.04, 0.66, "B_event = B_run + epsilon_event ; baseline = sigmoid(B_event)", color=TEXT, fontsize=8.1, family="monospace")
    ax.text(0.04, 0.565, "Joint baseline, peak, and decay population", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.49, "x=[logit(baseline), logit(peak), log(tDecay)] ~ Normal(mu, Sigma)", color=TEXT, fontsize=7.8, family="monospace")
    ax.text(0.04, 0.415, "Sample [peak, tDecay] conditional on the event baseline.", color=TEXT, fontsize=7.9)
    ax.text(0.04, 0.315, f"mu = ({mu[0]:.3f}, {mu[1]:.3f}, {mu[2]:.3f})", color=CYAN, fontsize=8.2, family="monospace")
    ax.text(
        0.04,
        0.235,
        "Sigma = [[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]]" % tuple(np.asarray(cov).ravel()),
        color=MUTED,
        fontsize=6.8,
        family="monospace",
    )
    ax.text(
        0.04,
        0.135,
        f"events/run = shifted-Poisson(mean={run['mean_events_per_run']:.2f}), clipped {run['minimum_events_per_run']}-{run['maximum_events_per_run']} | "
        f"peak clipped {temp['peak_fraction_bounds'][0]:g}-{temp['peak_fraction_bounds'][1]:g}",
        color=TEXT,
        fontsize=7.5,
    )
    ax.text(0.04, 0.055, "The profile stores calibration-population means/covariances, never individual test events.", color=MUTED, fontsize=7.6)


def draw_observation(fig, ev):
    cfg = ev["config"]
    ax = make_panel(fig, [0.512, 0.345, 0.463, 0.152], "07  Spatial GP, sensitivity, final observation", PURPLE)
    ax.text(0.04, 0.81, "Coordinate-correlated random field", color=PURPLE, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "Cov(z_i,z_j)=sigma^2 exp[-0.5 (distance_ij / ell)^2]", color=TEXT, fontsize=8.2, family="monospace")
    ax.text(0.04, 0.66, "z_q(t)=exp(-t/tauR) z0_q + [1-exp(-t/tauR)] zLate_q", color=TEXT, fontsize=7.9, family="monospace")
    ax.text(0.04, 0.565, "Event probability after target-peak scaling and clipping", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.49, "pEvent_q(t)=clip[s A(t) S_q(t) sensitivity_q exp(z_q(t)), 0, .999]", color=TEXT, fontsize=7.7, family="monospace")
    ax.text(0.04, 0.39, "Independent-survival combination with baseline", color=GREEN, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.315, "pError_q(t)=1-[1-b_q(t)][1-pEvent_q(t)]", color=TEXT, fontsize=8.5, family="monospace")
    ax.text(0.04, 0.24, "y_q(t) ~ Bernoulli[pError_q(t)]", color=TEXT, fontsize=8.5, family="monospace")
    res = cfg["spatial_residual"]
    ax.text(
        0.04,
        0.135,
        f"residual: log-SD {res['initial_log_sd'][0]:g}-{res['initial_log_sd'][1]:g} | ell "
        f"{res['correlation_length_mm'][0]:g}-{res['correlation_length_mm'][1]:g} mm | tauR "
        f"{res['decay_time_ms'][0]:g}-{res['decay_time_ms'][1]:g} ms",
        color=PURPLE,
        fontsize=7.5,
    )
    ax.text(0.04, 0.055, "The probability map and sampled 0/1 observations are distinct; repeated draws need not match bit-for-bit.", color=MUTED, fontsize=7.6)


def draw_algorithm(fig):
    ax = make_panel(fig, [0.025, 0.190, 0.463, 0.136], "08  Event-generation algorithm and outputs", BLUE)
    steps = [
        ("1", "run state", "baseline latent, events/run", GREEN),
        ("2", "event truth", "five axes, source, reflection", ORANGE),
        ("3", "arrival", "wavefront + correlated jitter", CYAN),
        ("4", "response", "A(t) x spatial kernel x GP", BLUE),
        ("5", "calibrate", "target peak via binary search", YELLOW),
        ("6", "observe", "combine baseline, then Bernoulli", GREEN),
    ]
    for i, (num, title, body, color) in enumerate(steps):
        col, row = i % 3, i // 3
        x, y = 0.04 + col * 0.315, 0.70 - row * 0.25
        ax.add_patch(Circle((x, y), 0.025, facecolor=color + "25", edgecolor=color, lw=1.1))
        ax.text(x, y, num, color=color, fontsize=7.8, ha="center", va="center", fontweight="bold")
        ax.text(x + 0.042, y + 0.018, title, color=color, fontsize=8.1, fontweight="bold", va="center")
        ax.text(x + 0.042, y - 0.027, body, color=TEXT, fontsize=7.1, va="center")
    rounded_box(
        ax,
        0.04,
        0.08,
        0.92,
        0.20,
        "OUTPUT",
        "simulated_events.npz: observations[event,time,qubit], time_ms, coords, baselines\n"
        "optional syndrome_events.npz: Pauli faults, stabilizer syndromes, detection events",
        BLUE,
        8.0,
        6.7,
    )
    ax.text(0.04, 0.025, "Syndrome layer implemented; graph proxy and RReCS-to-Pauli mapping are not hardware-calibrated yet.", color=RED, fontsize=7.4)


def draw_selection(fig, ev):
    old, new = ev["cv_old"], ev["cv_new"]
    ax = make_panel(fig, [0.512, 0.190, 0.463, 0.136], "09  Model selection with overfitting control", YELLOW)
    ax.text(0.04, 0.79, "Calibration-only grouped CV", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.70, "206 events / 58 recordings -> 5 folds | 3 common seeds x 256 simulations per candidate", color=TEXT, fontsize=7.8)
    chart = ax.inset_axes([0.05, 0.22, 0.43, 0.40])
    vals = [old.mean_score, new.mean_score]
    chart.barh([1, 0], vals, color=[MUTED, GREEN], height=0.52)
    chart.set_xlim(0, max(vals) * 1.18)
    chart.set_yticks([1, 0], ["frozen FAST", "unified v2"], fontsize=7, color=TEXT)
    chart.set_xticks([])
    chart.set_facecolor("none")
    for spine in chart.spines.values():
        spine.set_visible(False)
    for y, value in zip([1, 0], vals):
        chart.text(value + 0.03, y, f"{value:.3f}", color=TEXT, fontsize=7.5, va="center")
    improvement = 100 * (1 - new.mean_score / old.mean_score)
    ax.text(0.53, 0.57, f"CV score improved {improvement:.1f}%", color=GREEN, fontsize=10.0, fontweight="bold")
    ax.text(0.53, 0.45, f"map coverage       {100*old.mean_map_coverage:.1f}% -> {100*new.mean_map_coverage:.1f}%", color=TEXT, fontsize=7.8)
    ax.text(0.53, 0.35, f"pairwise coverage  {100*old.mean_pairwise_coverage:.1f}% -> {100*new.mean_pairwise_coverage:.1f}%", color=TEXT, fontsize=7.8)
    ax.text(0.53, 0.23, "Selected: unified_observation", color=BLUE, fontsize=8.5, fontweight="bold")
    ax.text(0.04, 0.095, "Rejected: broad beta, core-halo, and wider residual; unnecessary heavy-tail complexity was avoided.", color=MUTED, fontsize=7.5)
    ax.text(0.04, 0.025, "The 53 test events were unused for selection. Validation was inspected during development and is not fully blind.", color=RED, fontsize=7.3)


def result_row(ax, y, label, old, new, delta, good=True):
    ax.text(0.04, y, label, color=TEXT, fontsize=7.4, va="center")
    ax.text(0.58, y, old, color=MUTED, fontsize=7.3, ha="right", va="center")
    ax.text(0.78, y, new, color=TEXT, fontsize=7.3, ha="right", va="center", fontweight="bold")
    ax.text(0.96, y, delta, color=GREEN if good else ORANGE, fontsize=7.3, ha="right", va="center", fontweight="bold")


def draw_results(fig, ev):
    ax = make_panel(fig, [0.025, 0.045, 0.585, 0.126], "10  Real-data evaluation results", GREEN)
    old_raw, new_raw = ev["t_old_raw"], ev["t_new_raw"]
    old_shape, new_shape = ev["t_old_shape"], ev["t_new_shape"]
    so, sn = ev["sp_old"], ev["sp_new"]
    pct = lambda r: f"{100*r.inside_95pct_fraction:.1f}%"
    ax.text(0.04, 0.79, "TEMPORAL | held-out MAIN test n=53", color=GREEN, fontsize=8.6, fontweight="bold")
    ax.text(0.58, 0.79, "old", color=MUTED, fontsize=7, ha="right")
    ax.text(0.78, 0.79, "v2", color=MUTED, fontsize=7, ha="right")
    ax.text(0.96, 0.79, "change", color=MUTED, fontsize=7, ha="right")
    raw_coverage_change = 100 * (new_raw.inside_95pct_fraction - old_raw.inside_95pct_fraction)
    result_row(ax, 0.70, "raw coverage", pct(old_raw), pct(new_raw), f"{raw_coverage_change:+.1f} pp")
    raw_change = 100 * (new_raw.mean_nearest_rmse / old_raw.mean_nearest_rmse - 1)
    result_row(ax, 0.62, "raw nearest RMSE", f"{old_raw.mean_nearest_rmse:.4f}", f"{new_raw.mean_nearest_rmse:.4f}", f"{raw_change:+.1f}%", False)
    shape_coverage_change = 100 * (new_shape.inside_95pct_fraction - old_shape.inside_95pct_fraction)
    result_row(ax, 0.54, "normalized-shape coverage", pct(old_shape), pct(new_shape), f"{shape_coverage_change:+.1f} pp")
    shape_change = 100 * (new_shape.mean_nearest_rmse / old_shape.mean_nearest_rmse - 1)
    result_row(ax, 0.46, "normalized-shape RMSE", f"{old_shape.mean_nearest_rmse:.4f}", f"{new_shape.mean_nearest_rmse:.4f}", f"{shape_change:+.1f}%")
    ax.plot([0.04, 0.96], [0.405, 0.405], color=GRID, lw=1)
    ax.text(0.04, 0.35, "SPATIAL | separate MAIN validation n=56", color=BLUE, fontsize=8.6, fontweight="bold")
    map_delta = 100 * (sn.map_shape_nearest_rmse / so.map_shape_nearest_rmse - 1)
    result_row(ax, 0.27, "map coverage / RMSE", f"{100*so.map_shape_coverage:.1f}% / {so.map_shape_nearest_rmse:.5f}", f"{100*sn.map_shape_coverage:.0f}% / {sn.map_shape_nearest_rmse:.5f}", f"{map_delta:+.1f}% RMSE", map_delta < 0)
    pair_delta = 100 * (sn.pairwise_structure_nearest_rmse / so.pairwise_structure_nearest_rmse - 1)
    result_row(ax, 0.19, "pairwise coverage / RMSE", f"{100*so.pairwise_structure_coverage:.0f}% / {so.pairwise_structure_nearest_rmse:.6f}", f"{100*sn.pairwise_structure_coverage:.0f}% / {sn.pairwise_structure_nearest_rmse:.6f}", f"{pair_delta:+.1f}% RMSE")
    ax.text(0.04, 0.105, "FAST wavefront LOEO: arrival shape + apparent speed 15/15 | rise width 10/15 (3 real events x 5 seeds)", color=YELLOW, fontsize=7.1)
    ax.text(0.04, 0.035, "Coverage = fraction inside the simulated 95% region; it is not accuracy, so nearest RMSE is reported alongside it.", color=MUTED, fontsize=7.2)


def draw_interpretation(fig, ev):
    ax = make_panel(fig, [0.625, 0.045, 0.350, 0.126], "11  Interpretation and evidence limits", RED)
    bo, bn = ev["base_old"], ev["base_new"]
    po, pn = ev["peak_old"], ev["peak_new"]
    do, dn = ev["decay_old"], ev["decay_new"]
    bullet(ax, 0.76, GREEN, "Temporal", "baseline W1 %.4f -> %.4f; decay W1 %.2f -> %.2f ms" % (bo.wasserstein_distance, bn.wasserstein_distance, do.wasserstein_distance, dn.wasserstein_distance), body_x=0.29, size=7.8)
    bullet(ax, 0.64, ORANGE, "Peak caveat", "W1 %.4f -> %.4f; weak test events are overestimated" % (po.wasserstein_distance, pn.wasserstein_distance), body_x=0.29, size=7.8)
    bullet(ax, 0.52, BLUE, "Spatial", "local/pairwise correlation improved; nearest map did not", body_x=0.29, size=7.8)
    bullet(ax, 0.40, YELLOW, "Wavefront", "coarse arrival/speed agree; rise width remains uncertain", body_x=0.29, size=7.8)
    bullet(ax, 0.28, GREEN, "Use now", "GNN pretraining, stress tests, estimator benchmarks", body_x=0.29, size=7.8)
    bullet(ax, 0.16, RED, "Unvalidated", "another chip, phonon speed, microscopic QP physics, syndrome", body_x=0.29, size=7.8)
    ax.text(0.04, 0.055, "Conclusion: an overfitting-controlled Google-internal generator—not a replacement for real data or proof of external validity.", color=TEXT, fontsize=7.2)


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
    evidence = load_evidence()
    fig = plt.figure(figsize=(18, 24), facecolor=BG)
    fig.text(0.025, 0.982, "Final Radiation-Propagation Simulator v2", color=TEXT, fontsize=31, fontweight="bold", va="top")
    fig.text(
        0.025,
        0.961,
        "Physical motivation, generative theory, implementation equations, hierarchy, validation, results, and limits",
        color=MUTED,
        fontsize=14.0,
        va="top",
    )
    fig.text(
        0.975,
        0.972,
        "TECHNICAL DEEP DIVE  |  Google 26 qubits  |  unified_observation",
        color=CYAN,
        fontsize=10.8,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.52", facecolor=CYAN + "16", edgecolor=CYAN),
    )
    fig.text(
        0.975,
        0.950,
        "Phenomenological stochastic generator  /  not a microscopic transport solver",
        color=YELLOW,
        fontsize=9.3,
        ha="right",
        va="top",
    )

    draw_background(fig)
    draw_data_basis(fig)
    draw_graph(fig)
    draw_spatial_math(fig, evidence)
    draw_time_math(fig, evidence)
    draw_hierarchy(fig, evidence)
    draw_observation(fig, evidence)
    draw_algorithm(fig)
    draw_selection(fig, evidence)
    draw_results(fig, evidence)
    draw_interpretation(fig, evidence)

    fig.text(
        0.5,
        0.014,
        "Fidelity is not one accuracy number: evaluate temporal distributions, spatial correlation, individual maps, wavefronts, and external devices separately.",
        color=MUTED,
        fontsize=9.5,
        ha="center",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "final_model_technical_infographic_en.png"
    svg = OUT / "final_model_technical_infographic_en.svg"
    fig.savefig(png, dpi=180, facecolor=BG, bbox_inches="tight")
    fig.savefig(svg, facecolor=BG, bbox_inches="tight")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(png)
    print(svg)


if __name__ == "__main__":
    main()
