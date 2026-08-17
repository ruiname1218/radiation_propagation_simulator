#!/usr/bin/env python3
"""Create a standalone Japanese technical infographic for the final simulator model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from simulate_events import load_config


OUT = Path("infographic")
BG = "#06111F"
PANEL = "#0D2135"
PANEL2 = "#122A42"
TEXT = "#F5F8FC"
MUTED = "#AEC1D4"
CYAN = "#39C7E8"
BLUE = "#4B8DFF"
GREEN = "#43D5A2"
YELLOW = "#F7C654"
ORANGE = "#FF8C58"
RED = "#FF637C"
PURPLE = "#B288FF"
GRID = "#294963"


def make_panel(fig, xywh, title, accent=CYAN, title_size=14.0):
    x, y, w, h = xywh
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0), 1, 1,
            boxstyle="round,pad=0.012,rounding_size=0.028",
            facecolor=PANEL,
            edgecolor="#1D3D59",
            linewidth=1.4,
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    ax.text(0.028, 0.95, title, color=TEXT, fontsize=title_size, fontweight="bold", va="top")
    ax.plot([0.028, 0.19], [0.895, 0.895], color=accent, lw=3.2, solid_capstyle="round")
    return ax


def rounded_box(ax, x, y, w, h, title, body, color, title_size=10.2, body_size=8.4):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.009,rounding_size=0.022",
            facecolor=PANEL2,
            edgecolor=color,
            linewidth=1.15,
        )
    )
    ax.text(x + 0.035 * w, y + h - 0.13 * h, title, color=color, fontsize=title_size, fontweight="bold", va="top")
    ax.text(
        x + 0.035 * w, y + h - 0.32 * h, body,
        color=TEXT, fontsize=body_size, va="top", linespacing=1.42,
    )


def arrow(ax, start, end, color=CYAN, lw=1.7):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=14,
            linewidth=lw, color=color, shrinkA=4, shrinkB=4,
        )
    )


def pill(ax, x, y, w, text, color, size=8.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, 0.066,
            boxstyle="round,pad=0.004,rounding_size=0.020",
            facecolor=color + "22", edgecolor=color, linewidth=0.95,
        )
    )
    ax.text(x + w / 2, y + 0.033, text, color=color, fontsize=size, ha="center", va="center")


def bullet(ax, y, color, title, body, x=0.045, title_x=0.082, body_x=0.29, size=8.2):
    ax.add_patch(Circle((x, y), 0.012, facecolor=color, edgecolor="none"))
    ax.text(title_x, y + 0.008, title, color=color, fontsize=size, fontweight="bold", va="center")
    ax.text(body_x, y + 0.008, body, color=TEXT, fontsize=size - 0.35, va="center")


def load_evidence():
    config = load_config(Path("simulator_config.json"), Path("profiles/google_general_spatial_v2.json"))
    profile = json.loads(Path("profiles/google_general_spatial_v2.json").read_text())
    spatial = pd.read_csv("general_spatial_model_selection/validation_comparison.csv").set_index("candidate")
    cv = pd.read_csv("general_spatial_model_selection/calibration_cv_summary.csv").set_index("candidate")
    temporal = pd.read_csv("main_model_comparison/fidelity_summary.csv")
    scalar = pd.read_csv("main_model_comparison/scalar_comparison.csv")

    assert profile["calibration_provenance"]["selected_candidate"] == "unified_observation"

    def trow(model, group):
        row = temporal[
            (temporal.split == "test")
            & (temporal.model == model)
            & (temporal.feature_group == group)
        ]
        if len(row) != 1:
            raise RuntimeError(f"temporal result missing: {model}/{group}")
        return row.iloc[0]

    def srow(model, metric):
        row = scalar[
            (scalar.split == "test")
            & (scalar.model == model)
            & (scalar.metric == metric)
        ]
        if len(row) != 1:
            raise RuntimeError(f"scalar result missing: {model}/{metric}")
        return row.iloc[0]

    return {
        "config": config,
        "profile": profile,
        "sp_old": spatial.loc["frozen_fast"],
        "sp_new": spatial.loc["unified_observation"],
        "cv_old": cv.loc["frozen_fast"],
        "cv_new": cv.loc["unified_observation"],
        "t_old_raw": trow("legacy_fast_profile", "raw"),
        "t_new_raw": trow("hierarchical_main_profile", "raw"),
        "t_old_shape": trow("legacy_fast_profile", "normalized_shape"),
        "t_new_shape": trow("hierarchical_main_profile", "normalized_shape"),
        "base_old": srow("legacy_fast_profile", "baseline_error_fraction"),
        "base_new": srow("hierarchical_main_profile", "baseline_error_fraction"),
        "peak_old": srow("legacy_fast_profile", "peak_0_5ms_error_fraction"),
        "peak_new": srow("hierarchical_main_profile", "peak_0_5ms_error_fraction"),
        "decay_old": srow("legacy_fast_profile", "decay_tau_ms_0_40ms_fit"),
        "decay_new": srow("hierarchical_main_profile", "decay_tau_ms_0_40ms_fit"),
    }


def draw_background(fig):
    ax = make_panel(fig, [0.025, 0.815, 0.463, 0.132], "01  背景・何をモデル化しているか", CYAN)
    labels = [
        (0.10, "放射線\nimpact", ORANGE),
        (0.34, "基板内の\n励起", YELLOW),
        (0.58, "qubitの\n応答", BLUE),
        (0.82, "相関した\n0/1 error", GREEN),
    ]
    for i, (x, text, color) in enumerate(labels):
        ax.add_patch(Circle((x, 0.66), 0.062, facecolor=color + "25", edgecolor=color, lw=1.4))
        ax.text(x, 0.66, text, color=TEXT, fontsize=8.0, ha="center", va="center", fontweight="bold")
        if i < len(labels) - 1:
            arrow(ax, (x + 0.065, 0.66), (labels[i + 1][0] - 0.065, 0.66), GRID, 1.4)
    ax.text(
        0.045, 0.43,
        "目的: 微視的phonon輸送を直接解くのではなく、測定されたqubit error responseの\n"
        "時空間分布を再現し、GNN・epicenter推定器・stress test用データを生成する。",
        color=TEXT, fontsize=8.6, va="top", linespacing=1.45,
    )
    ax.text(0.045, 0.205, "stretched exponentialを使う理由", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(
        0.045, 0.105,
        "K(r)=exp[-(r/lambda)^beta]  |  beta=2: Gaussian  /  beta=1: exponential  /  beta<1: heavy tail",
        color=TEXT, fontsize=8.5, family="monospace",
    )
    ax.text(0.045, 0.035, "実データではGaussianや論文の単一profileより柔軟に適合。ただし経験則であり輸送方程式ではない。", color=MUTED, fontsize=7.7)


def draw_data_basis(fig):
    ax = make_panel(fig, [0.512, 0.815, 0.463, 0.132], "02  最終モデルを支える実データ", GREEN)
    rounded_box(
        ax, 0.035, 0.62, 0.43, 0.21, "FAST 空間・波面層",
        "3 events / 3 us / 26座標\nshape・lambda・beta・wavefront・speed・rise width",
        CYAN, 8.8, 7.0,
    )
    rounded_box(
        ax, 0.035, 0.37, 0.43, 0.21, "MAIN 観測階層",
        "315 events / 91 recordings\ncalibration 206 / validation 56 / temporal test 53",
        GREEN, 8.8, 7.0,
    )
    rounded_box(
        ax, 0.59, 0.37, 0.375, 0.46, "統合 v2",
        "FAST latent propagation\n+ MAIN observation hierarchy\n\n個別event map・epicenter・\nqubit固有補正は保存しない",
        BLUE, 9.3, 7.3,
    )
    arrow(ax, (0.465, 0.72), (0.59, 0.72), CYAN)
    arrow(ax, (0.465, 0.47), (0.59, 0.47), GREEN)
    bullet(ax, 0.255, GREEN, "漏洩防止", "60秒recording単位でgroup split", body_x=0.27, size=7.7)
    bullet(ax, 0.16, BLUE, "モデル選択", "calibrationだけで5-fold CV・9候補・3 seeds", body_x=0.27, size=7.7)
    bullet(ax, 0.065, YELLOW, "単純性", "one-standard-error ruleで最小複雑度を採用", body_x=0.27, size=7.7)


def draw_graph(fig):
    ax = make_panel(fig, [0.025, 0.685, 0.950, 0.112], "03  最終モデルの確率生成グラフ", BLUE)
    xs = np.linspace(0.055, 0.945, 9)
    stages = [
        ("RUN", "baseline状態\nevent数", GREEN),
        ("EVENT", "強度・回復\nshape・range", ORANGE),
        ("SOURCE", "1/2 epicenter\n境界image", YELLOW),
        ("ARRIVAL", "d/v + jitter\nsharp front", CYAN),
        ("KERNEL", "lambda(t)\nbeta(t)", BLUE),
        ("RESIDUAL", "空間GP\n時間相関", PURPLE),
        ("OBSERVE", "baseline\nsensitivity", GREEN),
        ("SCALE", "target peakへ\n分布較正", YELLOW),
        ("OUTPUT", "error / syndrome\n+ 真値label", TEXT),
    ]
    for i, (x, (title, body, color)) in enumerate(zip(xs, stages)):
        ax.add_patch(Circle((x, 0.59), 0.033, facecolor=color + "25", edgecolor=color, lw=1.3))
        ax.text(x, 0.59, str(i + 1), color=color, fontsize=8.5, fontweight="bold", ha="center", va="center")
        ax.text(x, 0.42, title, color=color, fontsize=7.4, fontweight="bold", ha="center")
        ax.text(x, 0.245, body, color=TEXT, fontsize=6.8, ha="center", va="top", linespacing=1.3)
        if i < len(xs) - 1:
            arrow(ax, (x + 0.037, 0.59), (xs[i + 1] - 0.037, 0.59), GRID, 1.25)
    ax.text(0.03, 0.075, "潜在伝播層（FAST）", color=CYAN, fontsize=8.0, fontweight="bold")
    ax.plot([0.14, 0.64], [0.085, 0.085], color=CYAN, lw=2.3)
    ax.text(0.675, 0.075, "観測階層（MAIN）", color=GREEN, fontsize=8.0, fontweight="bold")
    ax.plot([0.78, 0.965], [0.085, 0.085], color=GREEN, lw=2.3)


def draw_spatial_math(fig, ev):
    cfg = ev["config"]
    ax = make_panel(fig, [0.025, 0.515, 0.463, 0.152], "04  空間形状・複数source・境界", ORANGE)
    ax.text(0.04, 0.81, "楕円距離（面積を保つ変換）", color=ORANGE, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "d_ell = sqrt[(u/sqrt(a))^2 + (v*sqrt(a))^2]", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.635, "時間変化するstretched-exponential kernel", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.56, "K_q(t) = exp[-(d_ell,q / lambda(t)) ^ beta(t)]", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.465, "lambda(t) = lambda0 + (lambdaMax-lambda0)[1-exp(-t/tSpread)]", color=TEXT, fontsize=7.9, family="monospace")
    ax.text(0.04, 0.39, "beta(t)   = beta0 + (betaLate-beta0)[1-exp(-t/tBeta)]", color=TEXT, fontsize=7.9, family="monospace")
    ax.text(0.04, 0.29, "距離cutoff・source結合", color=BLUE, fontsize=9.0, fontweight="bold")
    ax.text(0.04, 0.215, "C(d)=sigmoid[(dMax-d)/wCut]", color=TEXT, fontsize=8.1, family="monospace")
    ax.text(0.04, 0.145, "S_q(t)=1-Product_k[1-w_k W_k K_k C_k]", color=TEXT, fontsize=8.1, family="monospace")
    ax.text(0.04, 0.055, "1/2 source + 四辺のimage source。reflectionは物理の厳密解ではなく境界効果のproxy。", color=MUTED, fontsize=7.6)

    chart = ax.inset_axes([0.61, 0.18, 0.35, 0.62])
    r = np.linspace(0, 9, 200)
    lam = 3.5
    for beta, color in [(0.8, PURPLE), (1.0, CYAN), (2.0, ORANGE)]:
        chart.plot(r, np.exp(-np.power(r / lam, beta)), color=color, lw=2, label=f"beta={beta:g}")
    chart.set_xlim(0, 9)
    chart.set_ylim(0, 1.02)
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
        0.60, 0.065,
        f"final profile: lambda={rng['initial_lambda_mm'][0]:g}-{rng['maximum_lambda_mm'][1]:g} mm | "
        f"beta={cfg['shape']['late_beta'][0]:g}-{cfg['shape']['initial_beta'][1]:g}",
        color=MUTED, fontsize=7.2,
    )


def draw_time_math(fig, ev):
    cfg = ev["config"]
    ax = make_panel(fig, [0.512, 0.515, 0.463, 0.152], "05  波面・時間振幅・見かけspeed", CYAN)
    ax.text(0.04, 0.81, "到達時刻とsharp wavefront", color=CYAN, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "tArrival_q = d_ell,q / v + delta_q", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.66, "W_q(t) = sigmoid[(t - tArrival_q) / wFront]", color=TEXT, fontsize=8.8, family="monospace")
    ax.text(0.04, 0.56, "prompt + slow rise + decay", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.485, "R(t)=rho+(1-rho) min{[1-exp(-t/tRise)]/[1-exp(-tPeak/tRise)],1}", color=TEXT, fontsize=7.4, family="monospace")
    ax.text(0.04, 0.41, "A(t)=Amax R(t) exp[-max(t-tPeak,0)/tDecay]", color=TEXT, fontsize=8.2, family="monospace")
    ax.text(0.04, 0.315, "重要: vは測定error responseの広がり速度。phonon group velocityそのものではない。", color=YELLOW, fontsize=7.6)

    chart = ax.inset_axes([0.61, 0.16, 0.35, 0.64])
    t = np.linspace(-0.2, 30, 500)
    positive = np.maximum(t, 0)
    rho, rise_t, peak_t, decay_t = 0.84, 0.08, 1.0, 16.0
    slow = 1 - np.exp(-positive / rise_t)
    norm = 1 - np.exp(-peak_t / rise_t)
    rise = rho + (1 - rho) * np.minimum(slow / norm, 1)
    amp = rise * np.exp(-np.maximum(positive - peak_t, 0) / decay_t)
    amp[t < 0] = 0
    chart.plot(t, amp, color=YELLOW, lw=2.3)
    chart.axvline(0, color=CYAN, ls="--", lw=1)
    chart.axvline(peak_t, color=ORANGE, ls=":", lw=1)
    chart.fill_between(t, 0, amp, color=YELLOW, alpha=0.12)
    chart.set_xlim(-0.2, 30)
    chart.set_ylim(0, 1.05)
    chart.set_xlabel("time after event [ms]", color=MUTED, fontsize=7)
    chart.set_ylabel("A(t) / Amax", color=MUTED, fontsize=7)
    chart.tick_params(labelsize=6.5, colors=MUTED)
    chart.grid(color=GRID, alpha=0.55)
    chart.set_facecolor("none")
    for spine in chart.spines.values():
        spine.set_color(GRID)
    p = cfg["propagation"]
    ax.text(
        0.60, 0.065,
        f"selected profile: ballistic only | v={p['ballistic_speed_m_per_s'][0]:g}-{p['ballistic_speed_m_per_s'][1]:g} m/s | "
        f"front={1000*p['front_width_ms'][0]:g}-{1000*p['front_width_ms'][1]:g} us",
        color=MUTED, fontsize=7.1,
    )


def draw_hierarchy(fig, ev):
    p = ev["profile"]
    run = p["run_hierarchy"]
    temp = p["temporal_population"]
    mu = temp["joint_transformed_mean"]
    cov = temp["joint_transformed_covariance"]
    ax = make_panel(fig, [0.025, 0.345, 0.463, 0.152], "06  MAIN由来のrun/event時間階層", GREEN)
    ax.text(0.04, 0.81, "recordingごとのbaseline状態", color=GREEN, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "B_run ~ Normal(muB, sigmaRun^2)", color=TEXT, fontsize=8.5, family="monospace")
    ax.text(0.04, 0.66, "B_event = B_run + epsilon_event ;  baseline = sigmoid(B_event)", color=TEXT, fontsize=8.1, family="monospace")
    ax.text(0.04, 0.565, "baseline・peak・decayの相関", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.49, "x = [logit(baseline), logit(peak), log(tDecay)] ~ Normal(mu, Sigma)", color=TEXT, fontsize=7.8, family="monospace")
    ax.text(0.04, 0.415, "[peak, tDecay] | baseline を条件付き多変量Normalからsample", color=TEXT, fontsize=7.9)
    ax.text(
        0.04, 0.315,
        f"mu = ({mu[0]:.3f}, {mu[1]:.3f}, {mu[2]:.3f})",
        color=CYAN, fontsize=8.2, family="monospace",
    )
    ax.text(
        0.04, 0.235,
        "Sigma = [[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]]"
        % tuple(np.asarray(cov).ravel()),
        color=MUTED, fontsize=6.8, family="monospace",
    )
    ax.text(
        0.04, 0.135,
        f"events/run = shifted-Poisson(mean={run['mean_events_per_run']:.2f}), clip {run['minimum_events_per_run']}-{run['maximum_events_per_run']} | "
        f"peak clip {temp['peak_fraction_bounds'][0]:g}-{temp['peak_fraction_bounds'][1]:g}",
        color=TEXT, fontsize=7.5,
    )
    ax.text(0.04, 0.055, "個々のtest eventを保存せず、calibration populationの平均・共分散だけをprofile化。", color=MUTED, fontsize=7.6)


def draw_observation(fig, ev):
    cfg = ev["config"]
    ax = make_panel(fig, [0.512, 0.345, 0.463, 0.152], "07  空間GP・感度・最終観測確率", PURPLE)
    ax.text(0.04, 0.81, "座標相関するランダム場", color=PURPLE, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.735, "Cov(z_i,z_j)=sigma^2 exp[-0.5 (distance_ij / ell)^2]", color=TEXT, fontsize=8.2, family="monospace")
    ax.text(0.04, 0.66, "z_q(t)=exp(-t/tauR) z0_q + [1-exp(-t/tauR)] zLate_q", color=TEXT, fontsize=7.9, family="monospace")
    ax.text(0.04, 0.565, "event確率（target peakでscale後clip）", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.49, "pEvent_q(t)=clip[s A(t) S_q(t) sensitivity_q exp(z_q(t)), 0, .999]", color=TEXT, fontsize=7.7, family="monospace")
    ax.text(0.04, 0.39, "baselineとの独立survival結合", color=GREEN, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.315, "pError_q(t)=1-[1-b_q(t)][1-pEvent_q(t)]", color=TEXT, fontsize=8.5, family="monospace")
    ax.text(0.04, 0.24, "y_q(t) ~ Bernoulli[pError_q(t)]", color=TEXT, fontsize=8.5, family="monospace")
    res = cfg["spatial_residual"]
    ax.text(
        0.04, 0.135,
        f"residual: log-SD {res['initial_log_sd'][0]:g}-{res['initial_log_sd'][1]:g} | ell "
        f"{res['correlation_length_mm'][0]:g}-{res['correlation_length_mm'][1]:g} mm | tauR "
        f"{res['decay_time_ms'][0]:g}-{res['decay_time_ms'][1]:g} ms",
        color=PURPLE, fontsize=7.5,
    )
    ax.text(0.04, 0.055, "同じ確率mapでも0/1出力は毎回異なる。確率と観測bitを分離した生成モデル。", color=MUTED, fontsize=7.6)


def draw_algorithm(fig):
    ax = make_panel(fig, [0.025, 0.190, 0.463, 0.136], "08  1イベントの生成アルゴリズムと出力", BLUE)
    steps = [
        ("1", "run state", "baseline latent・events/run", GREEN),
        ("2", "event truth", "5軸・source・reflection", ORANGE),
        ("3", "arrival", "wavefront + correlated jitter", CYAN),
        ("4", "response", "A(t) x spatial kernel x GP", BLUE),
        ("5", "calibrate", "target peakへbinary search", YELLOW),
        ("6", "observe", "baseline結合 -> Bernoulli", GREEN),
    ]
    for i, (num, title, body, color) in enumerate(steps):
        col = i % 3
        row = i // 3
        x = 0.04 + col * 0.315
        y = 0.70 - row * 0.25
        ax.add_patch(Circle((x, y), 0.025, facecolor=color + "25", edgecolor=color, lw=1.1))
        ax.text(x, y, num, color=color, fontsize=7.8, ha="center", va="center", fontweight="bold")
        ax.text(x + 0.042, y + 0.018, title, color=color, fontsize=8.1, fontweight="bold", va="center")
        ax.text(x + 0.042, y - 0.027, body, color=TEXT, fontsize=7.1, va="center")
    rounded_box(
        ax, 0.04, 0.08, 0.92, 0.20, "OUTPUT",
        "simulated_events.npz: observations[event,time,qubit], time_ms, coords, baselines\n"
        "optional syndrome_events.npz: Pauli faults, stabilizer syndrome, detection events",
        BLUE, 8.0, 6.7,
    )
    ax.text(0.04, 0.025, "syndrome層は実装済み。ただしgraph proxyとRReCS→Pauli変換は実syndromeに未較正。", color=RED, fontsize=7.4)


def draw_selection(fig, ev):
    old = ev["cv_old"]
    new = ev["cv_new"]
    ax = make_panel(fig, [0.512, 0.190, 0.463, 0.136], "09  過学習を抑えたモデル選択", YELLOW)
    ax.text(0.04, 0.79, "calibration-only grouped CV", color=YELLOW, fontsize=9.2, fontweight="bold")
    ax.text(0.04, 0.70, "206 events / 58 recordings -> 5 folds | 各候補3 seeds x 256 simulations", color=TEXT, fontsize=7.8)
    chart = ax.inset_axes([0.05, 0.22, 0.43, 0.40])
    vals = [old["mean_score"], new["mean_score"]]
    chart.barh([1, 0], vals, color=[MUTED, GREEN], height=0.52)
    chart.set_xlim(0, max(vals) * 1.18)
    chart.set_yticks([1, 0], ["frozen FAST", "unified v2"], fontsize=7, color=TEXT)
    chart.set_xticks([])
    chart.set_facecolor("none")
    for spine in chart.spines.values():
        spine.set_visible(False)
    for y, value in zip([1, 0], vals):
        chart.text(value + 0.03, y, f"{value:.3f}", color=TEXT, fontsize=7.5, va="center")
    improvement = 100 * (1 - new["mean_score"] / old["mean_score"])
    ax.text(0.53, 0.57, f"CV score  {improvement:.1f}% 改善", color=GREEN, fontsize=10.0, fontweight="bold")
    ax.text(0.53, 0.45, f"map coverage       {100*old['mean_map_coverage']:.1f}% -> {100*new['mean_map_coverage']:.1f}%", color=TEXT, fontsize=7.8)
    ax.text(0.53, 0.35, f"pairwise coverage  {100*old['mean_pairwise_coverage']:.1f}% -> {100*new['mean_pairwise_coverage']:.1f}%", color=TEXT, fontsize=7.8)
    ax.text(0.53, 0.23, "採用: unified_observation", color=BLUE, fontsize=8.5, fontweight="bold")
    ax.text(0.04, 0.095, "不採用: broad beta / core-halo / wider residual。heavy tailへ直接合わせる複雑化を避けた。", color=MUTED, fontsize=7.5)
    ax.text(0.04, 0.025, "test 53 eventsは選択に未使用。validationは開発中に確認済みなので完全blindではない。", color=RED, fontsize=7.3)


def result_row(ax, y, label, old, new, delta, good=True):
    ax.text(0.04, y, label, color=TEXT, fontsize=7.4, va="center")
    ax.text(0.58, y, old, color=MUTED, fontsize=7.3, ha="right", va="center")
    ax.text(0.78, y, new, color=TEXT, fontsize=7.3, ha="right", va="center", fontweight="bold")
    ax.text(0.96, y, delta, color=GREEN if good else ORANGE, fontsize=7.3, ha="right", va="center", fontweight="bold")


def draw_results(fig, ev):
    ax = make_panel(fig, [0.025, 0.045, 0.585, 0.126], "10  実データ評価の結果", GREEN)
    old_raw, new_raw = ev["t_old_raw"], ev["t_new_raw"]
    old_shape, new_shape = ev["t_old_shape"], ev["t_new_shape"]
    so, sn = ev["sp_old"], ev["sp_new"]
    pct = lambda r: f"{100*r['inside_95pct_fraction']:.1f}%"
    ax.text(0.04, 0.79, "時間 | MAIN held-out test n=53", color=GREEN, fontsize=8.6, fontweight="bold")
    ax.text(0.58, 0.79, "旧", color=MUTED, fontsize=7, ha="right")
    ax.text(0.78, 0.79, "v2", color=MUTED, fontsize=7, ha="right")
    ax.text(0.96, 0.79, "変化", color=MUTED, fontsize=7, ha="right")
    raw_coverage_change = 100 * (new_raw.inside_95pct_fraction - old_raw.inside_95pct_fraction)
    result_row(ax, 0.70, "raw coverage", pct(old_raw), pct(new_raw), f"{raw_coverage_change:+.1f} pp")
    raw_change = 100 * (new_raw.mean_nearest_rmse / old_raw.mean_nearest_rmse - 1)
    result_row(ax, 0.62, "raw nearest RMSE", f"{old_raw.mean_nearest_rmse:.4f}", f"{new_raw.mean_nearest_rmse:.4f}", f"{raw_change:+.1f}%", False)
    shape_coverage_change = 100 * (new_shape.inside_95pct_fraction - old_shape.inside_95pct_fraction)
    result_row(ax, 0.54, "normalized shape coverage", pct(old_shape), pct(new_shape), f"{shape_coverage_change:+.1f} pp")
    shape_change = 100 * (new_shape.mean_nearest_rmse / old_shape.mean_nearest_rmse - 1)
    result_row(ax, 0.46, "normalized shape RMSE", f"{old_shape.mean_nearest_rmse:.4f}", f"{new_shape.mean_nearest_rmse:.4f}", f"{shape_change:+.1f}%")
    ax.plot([0.04, 0.96], [0.405, 0.405], color=GRID, lw=1)
    ax.text(0.04, 0.35, "空間 | separate MAIN validation n=56", color=BLUE, fontsize=8.6, fontweight="bold")
    map_delta = 100 * (sn.map_shape_nearest_rmse / so.map_shape_nearest_rmse - 1)
    result_row(ax, 0.27, "map coverage / RMSE", f"{100*so.map_shape_coverage:.1f}% / {so.map_shape_nearest_rmse:.5f}", f"{100*sn.map_shape_coverage:.0f}% / {sn.map_shape_nearest_rmse:.5f}", f"{map_delta:+.1f}% RMSE", map_delta < 0)
    pair_delta = 100 * (sn.pairwise_structure_nearest_rmse / so.pairwise_structure_nearest_rmse - 1)
    result_row(ax, 0.19, "pairwise coverage / RMSE", f"{100*so.pairwise_structure_coverage:.0f}% / {so.pairwise_structure_nearest_rmse:.6f}", f"{100*sn.pairwise_structure_coverage:.0f}% / {sn.pairwise_structure_nearest_rmse:.6f}", f"{pair_delta:+.1f}% RMSE")
    ax.text(0.04, 0.105, "FAST wavefront LOEO: arrival shape・見かけspeed 15/15 | rise width 10/15（3実event x 5 seeds）", color=YELLOW, fontsize=7.1)
    ax.text(0.04, 0.035, "coverage = simulationの95%領域に入った割合。正解率ではないため、nearest RMSEを必ず併記。", color=MUTED, fontsize=7.2)


def draw_interpretation(fig, ev):
    ax = make_panel(fig, [0.625, 0.045, 0.350, 0.126], "11  分析結果・信頼できる範囲", RED)
    base_old, base_new = ev["base_old"], ev["base_new"]
    peak_old, peak_new = ev["peak_old"], ev["peak_new"]
    decay_old, decay_new = ev["decay_old"], ev["decay_new"]
    bullet(ax, 0.76, GREEN, "時間分布", "baseline W1 %.4f -> %.4f; decay W1 %.2f -> %.2f ms" % (
        base_old.wasserstein_distance, base_new.wasserstein_distance,
        decay_old.wasserstein_distance, decay_new.wasserstein_distance), body_x=0.29, size=7.8)
    bullet(ax, 0.64, ORANGE, "peak課題", "W1 %.4f -> %.4f と悪化。testの弱いeventを過大評価" % (
        peak_old.wasserstein_distance, peak_new.wasserstein_distance), body_x=0.29, size=7.8)
    bullet(ax, 0.52, BLUE, "空間", "近距離相関は改善。個別mapの最短距離はほぼ不変", body_x=0.29, size=7.8)
    bullet(ax, 0.40, YELLOW, "波面", "粗いarrival/speedは整合。rise widthは不確実", body_x=0.29, size=7.8)
    bullet(ax, 0.28, GREEN, "適用", "GNN pretraining・stress test・推定器benchmark", body_x=0.29, size=7.8)
    bullet(ax, 0.16, RED, "未検証", "別chip・実phonon速度・微視的QP物理・syndrome", body_x=0.29, size=7.8)
    ax.text(0.04, 0.055, "結論: Google内部で過学習を抑えた現象論的generator。実データの完全代替や外部一般化の証明ではない。", color=TEXT, fontsize=7.2)


def main():
    matplotlib.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.monospace": ["DejaVu Sans Mono"],
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
        }
    )
    evidence = load_evidence()

    fig = plt.figure(figsize=(18, 24), facecolor=BG)
    fig.text(0.025, 0.982, "最終版・放射線伝播シミュレータ v2", color=TEXT, fontsize=31, fontweight="bold", va="top")
    fig.text(
        0.025, 0.961,
        "モデルの背景、確率生成理論、実装数式、階層構造、検証設計、結果と限界",
        color=MUTED, fontsize=14.5, va="top",
    )
    fig.text(
        0.975, 0.972,
        "TECHNICAL DEEP DIVE  |  Google 26 qubits  |  unified_observation",
        color=CYAN, fontsize=10.8, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.52", facecolor=CYAN + "16", edgecolor=CYAN),
    )
    fig.text(
        0.975, 0.950,
        "現象論的・確率的モデル  /  microscopic transport solverではない",
        color=YELLOW, fontsize=9.3, ha="right", va="top",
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
        0.5, 0.014,
        "最終的な忠実度は1個のaccuracyでは表せない：時間分布・空間相関・個別map・wavefront・外部deviceを分けて評価する。",
        color=MUTED, fontsize=9.5, ha="center",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "final_model_technical_infographic_ja.png"
    svg = OUT / "final_model_technical_infographic_ja.svg"
    fig.savefig(png, dpi=180, facecolor=BG, bbox_inches="tight")
    fig.savefig(svg, facecolor=BG, bbox_inches="tight")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(png)
    print(svg)


if __name__ == "__main__":
    main()
