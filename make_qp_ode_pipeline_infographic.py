#!/usr/bin/env python3
"""Create English and Japanese pipeline infographics for the QP-ODE simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


NAVY = "#0B1739"
TEXT = "#172033"
MUTED = "#5E6B7D"
GRID = "#D8E1EC"
BG = "#F5F8FC"
WHITE = "#FFFFFF"
BLUE = "#2675D8"
CYAN = "#12A9C7"
PURPLE = "#7656C9"
ORANGE = "#E7862A"
RED = "#D9534F"
GREEN = "#2C9B72"
YELLOW = "#D4A72C"
GRAY = "#78879A"


COPY = {
    "en": {
        "title": "Physics-informed QP-ODE simulator: end-to-end pipeline",
        "subtitle": "From a radiation event to qubit response, Pauli faults, syndrome data, and GNN-ready labels",
        "stage": "MODEL PIPELINE",
        "s1": ("1  Event + device", "epicenter  •  strength  •  duration\nqubit coordinates"),
        "s2": ("2  Spatial drive", "shape  •  range  •  wavefront  •  speed\ng_i(t): QP generation at each qubit"),
        "s3": ("3  QP dynamics", "dx_i/dt = g_i(t) - s x_i - r x_i^2"),
        "s4": ("4  Qubit error channel", "x_qp  ->  shorter T1\nT1/T2  ->  pX, pY, pZ"),
        "s5": ("5  QEC measurement", "Pauli faults  ->  CSS checks\nsyndrome  ->  detection events"),
        "s6": ("6  GNN-ready data", "input: graph + detection events\ntarget: true epicenter"),
        "meaning": "ONE EVENT MOVING THROUGH THE MODEL",
        "trace_note": "Illustrative normalized traces — not measured values",
        "g": "QP generation  g(t)",
        "x": "QP density  x_qp(t)",
        "t1": "effective T1(t)",
        "p": "error probability",
        "io": "SAVED OUTPUTS",
        "outputs": "One event contains",
        "output_body": "response probability  •  x_qp  •  T1\nPauli faults  •  syndrome  •  detection events\ntrue epicenter  •  event parameters",
        "status": "MODEL STATUS",
        "green_head": "Google-data calibrated",
        "green_body": "spatial drive, wavefront, event population",
        "orange_head": "New physics-informed layer",
        "orange_body": "QP-ODE and T1/T2 conversion need hardware calibration",
        "gray_head": "Current QEC layout is a proxy",
        "gray_body": "replace it with the real surface-code circuit",
        "takeaway": "Plain-language view",
        "takeaway_body": "Radiation creates quasiparticles  ->  T1 becomes shorter  ->  Pauli errors increase\nQEC checks turn the errors into patterns that a GNN can use to estimate the epicenter.",
        "scope": "Scope: a physics-informed bridge from the validated Google spatial model to QEC data — not a microscopic phonon-transport solver.",
        "legend_cal": "calibrated/shared",
        "legend_phy": "new QP-ODE layer",
        "legend_qec": "QEC / learning layer",
    },
    "ja": {
        "title": "物理情報を組み込んだQP-ODEシミュレータ：全体パイプライン",
        "subtitle": "放射線イベントからqubit応答、Pauli fault、syndrome data、GNN用教師ラベルまで",
        "stage": "モデル全体の流れ",
        "s1": ("1  イベント＋デバイス", "epicenter・強度・継続時間\nqubit座標"),
        "s2": ("2  空間的な広がり", "形・範囲・wavefront・速度\ng_i(t)：各qubitでのQP生成率"),
        "s3": ("3  QPの時間発展", "dx_i/dt = g_i(t) - s x_i - r x_i^2"),
        "s4": ("4  Qubit errorへ変換", "x_qp  ->  T1低下\nT1/T2  ->  pX, pY, pZ"),
        "s5": ("5  QECによる観測", "Pauli fault  ->  CSS check\nsyndrome  ->  detection event"),
        "s6": ("6  GNN用データ", "入力：graph＋detection event\n正解：真のepicenter"),
        "meaning": "1イベントがモデル内部を通るときの変化",
        "trace_note": "正規化した説明用の曲線です。実測値ではありません",
        "g": "QP生成率  g(t)",
        "x": "QP密度  x_qp(t)",
        "t1": "実効T1(t)",
        "p": "error確率",
        "io": "保存される出力",
        "outputs": "1イベントに含まれるもの",
        "output_body": "応答確率・x_qp・T1\nPauli fault・syndrome・detection event\n真のepicenter・イベントparameter",
        "status": "モデルの現在地",
        "green_head": "Googleデータで較正済み",
        "green_body": "空間的な広がり・wavefront・event分布",
        "orange_head": "新しい物理情報付きレイヤー",
        "orange_body": "QP-ODEとT1/T2変換はhardware較正が必要",
        "gray_head": "現在のQEC配置はproxy",
        "gray_body": "実際のsurface-code回路への置き換えが必要",
        "takeaway": "非常に簡単にいうと",
        "takeaway_body": "放射線でQPが増える  ->  T1が短くなる  ->  Pauli errorが増える\nQEC checkがerrorをpatternへ変換し、GNNがepicenter推定に使います。",
        "scope": "範囲：検証済みGoogle空間モデルをQEC dataへ接続する物理情報付きbridgeです。微視的なphonon輸送solverではありません。",
        "legend_cal": "較正済み／共通部分",
        "legend_phy": "新しいQP-ODE層",
        "legend_qec": "QEC／学習層",
    },
}


def configure_font(lang: str) -> None:
    if lang == "ja":
        path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
        if Path(path).exists():
            fm.fontManager.addfont(path)
            plt.rcParams["font.family"] = fm.FontProperties(fname=path).get_name()
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "none"


def rounded(ax, xy, width, height, face, edge=GRID, radius=0.02, lw=1.2):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, color=GRAY, lw=1.8):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            color=color,
            linewidth=lw,
            transform=ax.transAxes,
            shrinkA=1,
            shrinkB=1,
            zorder=8,
        )
    )


def panel(fig, rect, title, accent):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    rounded(ax, (0, 0), 1, 1, WHITE, GRID, 0.025, 1.2)
    ax.add_patch(
        FancyBboxPatch(
            (0, 0.91), 1, 0.09,
            boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=accent,
            edgecolor=accent,
            transform=ax.transAxes,
        )
    )
    ax.text(0.028, 0.955, title, transform=ax.transAxes, ha="left", va="center",
            fontsize=13.5, fontweight="bold", color=WHITE)
    return ax


def draw_chip_icon(ax, x, y, size):
    rounded(ax, (x, y), size, size, "#EDF5FF", BLUE, 0.01, 1.0)
    gx = np.linspace(x + 0.18 * size, x + 0.82 * size, 4)
    gy = np.linspace(y + 0.18 * size, y + 0.82 * size, 4)
    for xx in gx:
        for yy in gy:
            ax.add_patch(Circle((xx, yy), 0.022 * size, transform=ax.transAxes,
                                facecolor=BLUE, edgecolor="none", zorder=4))
    ex, ey = x + 0.42 * size, y + 0.58 * size
    for rr, alpha in [(0.34, 0.18), (0.22, 0.25), (0.11, 0.38)]:
        ax.add_patch(Circle((ex, ey), rr * size, transform=ax.transAxes,
                            facecolor=ORANGE, edgecolor=ORANGE, alpha=alpha, zorder=3))
    ax.plot([ex], [ey], marker="*", ms=8, color=RED, transform=ax.transAxes, zorder=5)


def draw_pipeline(fig, c):
    ax = fig.add_axes([0.025, 0.555, 0.95, 0.335])
    ax.set_axis_off()
    ax.text(0.0, 1.010, c["stage"], transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", color=MUTED, va="bottom")
    stages = [c[f"s{i}"] for i in range(1, 7)]
    colors = [BLUE, CYAN, ORANGE, ORANGE, PURPLE, GREEN]
    x0, gap = 0.002, 0.014
    w = (0.996 - 5 * gap) / 6
    y, h = 0.08, 0.84
    for i, ((head, body), color) in enumerate(zip(stages, colors)):
        x = x0 + i * (w + gap)
        rounded(ax, (x, y), w, h, WHITE, color, 0.018, 1.8)
        ax.add_patch(FancyBboxPatch(
            (x, y + h - 0.19), w, 0.19,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=color, edgecolor=color, transform=ax.transAxes,
        ))
        ax.text(x + w / 2, y + h - 0.095, head, transform=ax.transAxes,
                ha="center", va="center", color=WHITE, fontsize=10.1,
                fontweight="bold")
        ax.text(x + w / 2, y + h - 0.265, body, transform=ax.transAxes,
                ha="center", va="top", color=TEXT,
                fontsize=9.1 if i != 2 else 8.7,
                family="monospace" if i == 2 and c is COPY["en"] else None,
                linespacing=1.45)
        if i == 0:
            draw_chip_icon(ax, x + 0.27 * w, y + 0.075, 0.46 * w)
        elif i == 1:
            for rr, alpha in [(0.070, 0.13), (0.047, 0.21), (0.023, 0.35)]:
                ax.add_patch(Circle((x + w / 2, y + 0.18), rr,
                                    transform=ax.transAxes, facecolor=CYAN,
                                    edgecolor=CYAN, alpha=alpha))
        elif i == 2:
            xx = np.linspace(x + 0.18*w, x + 0.82*w, 80)
            local = (xx - (x + 0.18*w)) / (0.64*w)
            yy1 = y + 0.12 + 0.13*np.exp(-5*local)
            yy2 = y + 0.10 + 0.18*local*np.exp(-2.5*local)
            ax.plot(xx, yy1, color=CYAN, lw=1.8, transform=ax.transAxes)
            ax.plot(xx, yy2, color=ORANGE, lw=1.8, transform=ax.transAxes)
        elif i == 3:
            ax.text(x + 0.36*w, y + 0.17, "T1", transform=ax.transAxes,
                    color=BLUE, fontsize=13, fontweight="bold", ha="center")
            arrow(ax, (x + 0.52*w, y + 0.22), (x + 0.52*w, y + 0.11), RED, 1.6)
            for j, lab in enumerate(("X", "Y", "Z")):
                ax.add_patch(Circle((x + (0.64 + 0.10*j)*w, y + 0.16), 0.011,
                                    transform=ax.transAxes, facecolor="#FFF3DF",
                                    edgecolor=ORANGE, lw=1.2))
                ax.text(x + (0.64 + 0.10*j)*w, y + 0.16, lab, transform=ax.transAxes,
                        ha="center", va="center", fontsize=6.8, color=ORANGE, fontweight="bold")
        elif i == 4:
            rng = np.random.default_rng(4)
            dots = rng.integers(0, 2, 30)
            for k, value in enumerate(dots):
                xx = x + 0.18 * w + (k % 10) * 0.07 * w
                yy = y + 0.10 + (k // 10) * 0.035
                ax.add_patch(Circle((xx, yy), 0.006, transform=ax.transAxes,
                                    facecolor=PURPLE if value else GRID, edgecolor="none"))
        elif i == 5:
            nodes = [(x + 0.32*w, y+0.14), (x+0.50*w, y+0.23), (x+0.68*w, y+0.14)]
            for a, b in [(0, 1), (1, 2), (0, 2)]:
                ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]],
                        color=GREEN, lw=1.2, transform=ax.transAxes)
            for xx, yy in nodes:
                ax.add_patch(Circle((xx, yy), 0.009, transform=ax.transAxes,
                                    facecolor=WHITE, edgecolor=GREEN, lw=1.2))
        if i < 5:
            arrow(ax, (x + w + 0.001, y + h / 2),
                  (x + w + gap - 0.001, y + h / 2), colors[i + 1], 1.4)


def draw_traces(fig, c):
    ax = panel(fig, [0.025, 0.205, 0.36, 0.315], c["meaning"], ORANGE)
    ax.text(0.04, 0.845, c["trace_note"], transform=ax.transAxes,
            fontsize=8.8, color=MUTED)
    chart = ax.inset_axes([0.10, 0.15, 0.84, 0.62])
    t = np.linspace(-0.8, 10, 500)
    tp = np.maximum(t, 0)
    g = np.where(t >= 0, np.exp(-tp / 1.15), 0)
    dt = t[1] - t[0]
    x = np.zeros_like(t)
    for k in range(1, len(t)):
        x[k] = max(x[k-1] + dt * (1.4*g[k-1] - 0.34*x[k-1] - 0.25*x[k-1]**2), 0)
    x /= max(x.max(), 1e-9)
    t1 = 1 - 0.72*x
    p = 1 - np.exp(-2.0*x)
    chart.plot(t, g, color=CYAN, lw=2.2, label=c["g"])
    chart.plot(t, x, color=ORANGE, lw=2.2, label=c["x"])
    chart.plot(t, t1, color=BLUE, lw=2.2, label=c["t1"])
    chart.plot(t, p, color=PURPLE, lw=2.2, label=c["p"])
    chart.axvline(0, color=RED, lw=1.1, ls="--", alpha=0.8)
    chart.set_xlim(-0.8, 10)
    chart.set_ylim(-0.02, 1.05)
    chart.set_xlabel("time after arrival" if c is COPY["en"] else "到着後の時間", fontsize=9.0, color=MUTED)
    chart.set_ylabel("normalized value" if c is COPY["en"] else "正規化した値", fontsize=9.0, color=MUTED)
    chart.tick_params(labelsize=8.0, colors=MUTED)
    chart.grid(color=GRID, lw=0.7, alpha=0.7)
    chart.legend(loc="upper right", frameon=False, fontsize=8.0)
    for spine in chart.spines.values():
        spine.set_color(GRID)


def draw_io(fig, c):
    ax = panel(fig, [0.405, 0.205, 0.275, 0.315], c["io"], BLUE)
    rounded(ax, (0.055, 0.12), 0.89, 0.69, "#EEF5FF", BLUE, 0.02, 1.2)
    ax.text(0.095, 0.72, c["outputs"], transform=ax.transAxes, color=BLUE,
            fontsize=12.0, fontweight="bold", va="center")
    ax.text(0.095, 0.61, c["output_body"], transform=ax.transAxes, color=TEXT,
            fontsize=9.6, va="top", linespacing=1.75)
    ax.text(0.095, 0.22, "[T,N]  ->  [R,N]  ->  [R,M]" , transform=ax.transAxes,
            color=MUTED, fontsize=9.0, family="monospace")


def status_item(ax, y, color, head, body):
    ax.add_patch(Circle((0.065, y + 0.02), 0.018, transform=ax.transAxes,
                        facecolor=color, edgecolor="none"))
    ax.text(0.105, y + 0.045, head, transform=ax.transAxes, color=color,
            fontsize=10.0, fontweight="bold", va="center")
    ax.text(0.105, y - 0.008, body, transform=ax.transAxes, color=TEXT,
            fontsize=8.0, va="top", linespacing=1.35)


def draw_status(fig, c):
    ax = panel(fig, [0.70, 0.205, 0.275, 0.315], c["status"], GREEN)
    status_item(ax, 0.73, GREEN, c["green_head"], c["green_body"])
    status_item(ax, 0.46, ORANGE, c["orange_head"], c["orange_body"])
    status_item(ax, 0.19, GRAY, c["gray_head"], c["gray_body"])


def draw_footer(fig, c):
    ax = fig.add_axes([0.025, 0.055, 0.95, 0.115])
    ax.set_axis_off()
    rounded(ax, (0, 0.20), 1, 0.80, NAVY, NAVY, 0.02, 1.0)
    ax.text(0.025, 0.76, c["takeaway"], transform=ax.transAxes, fontsize=11.5,
            fontweight="bold", color="#70D7FF", va="center")
    ax.text(0.025, 0.49, c["takeaway_body"], transform=ax.transAxes, fontsize=10.2,
            color=WHITE, va="center", linespacing=1.45)
    ax.text(0.025, 0.07, c["scope"], transform=ax.transAxes, fontsize=8.0,
            color=MUTED, va="center")


LARGE_COPY = {
    "en": {
        "title": "QP-ODE simulator pipeline",
        "subtitle": "Radiation event  ->  qubit errors  ->  syndrome data  ->  epicenter learning",
        "steps": [
            ("1  EVENT", "Epicenter\nStrength\nDuration", BLUE),
            ("2  SPATIAL DRIVE", "Shape  •  range  •  speed\ng_i(t) at every qubit", CYAN),
            ("3  QP-ODE", "dx_i/dt = g_i(t)\n- s x_i - r x_i^2", ORANGE),
            ("4  QUBIT ERRORS", "x_qp increases  ->  T1 falls\nPauli errors increase", RED),
            ("5  SYNDROME + GNN", "QEC checks  ->  detection events\nGNN  ->  epicenter", PURPLE),
        ],
        "saved_head": "SAVED FOR EVERY EVENT",
        "saved": "response  •  x_qp  •  T1  •  Pauli faults\nsyndrome  •  detection events  •  true epicenter",
        "status_head": "HONEST MODEL STATUS",
        "status_good": "CALIBRATED WITH GOOGLE DATA",
        "status_good_body": "spatial pattern  •  wavefront  •  event distribution",
        "status_need": "STILL NEEDS HARDWARE CALIBRATION",
        "status_need_body": "QP rates  •  T1/T2 mapping  •  real QEC circuit",
        "summary": "Radiation creates QPs  ->  T1 becomes shorter  ->  errors rise  ->  QEC produces patterns  ->  GNN estimates the epicenter",
        "scope": "Physics-informed QP bridge; not a microscopic phonon-transport solver.",
    },
    "ja": {
        "title": "QP-ODEシミュレータ：全体の流れ",
        "subtitle": "放射線イベント  ->  qubit error  ->  syndrome data  ->  epicenter学習",
        "steps": [
            ("1  イベント", "Epicenter\n強度\n継続時間", BLUE),
            ("2  空間的な広がり", "形・範囲・速度\n各qubitの g_i(t)", CYAN),
            ("3  QP-ODE", "dx_i/dt = g_i(t)\n- s x_i - r x_i^2", ORANGE),
            ("4  QUBIT ERROR", "x_qp 増加  ->  T1低下\nPauli error 増加", RED),
            ("5  SYNDROME＋GNN", "QEC check  ->  detection event\nGNN  ->  epicenter", PURPLE),
        ],
        "saved_head": "イベントごとに保存",
        "saved": "応答確率・x_qp・T1・Pauli fault\nsyndrome・detection event・真のepicenter",
        "status_head": "モデルの現在地",
        "status_good": "GOOGLEデータで較正済み",
        "status_good_body": "空間pattern・wavefront・event分布",
        "status_need": "HARDWARE較正がまだ必要",
        "status_need_body": "QP rate・T1/T2変換・実際のQEC回路",
        "summary": "放射線でQP増加  ->  T1低下  ->  error増加  ->  QECがpattern生成  ->  GNNがepicenter推定",
        "scope": "物理情報付きQP bridgeです。微視的なphonon輸送solverではありません。",
    },
}


MATH_COPY = {
    "en": {
        "title": "QP-ODE simulator: complete mathematical pipeline",
        "subtitle": "Patel's five event controls flow through the spatial model, QP dynamics, qubit channel, and syndrome generator",
        "axes_head": "INPUT — PATEL'S FIVE AXES",
        "axes": [
            ("1  SPREAD SHAPE", "circular • elliptical\nother profiles"),
            ("2  SPREAD SPEED", "apparent wavefront\nspeed  v"),
            ("3  MAX DISTANCE", "affected range\nd_max"),
            ("4  EPICENTER", "source location\n(x0, y0)"),
            ("5  STRENGTH", "amplitude +\nspatial falloff"),
        ],
        "panels": [
            ("1  SPATIAL FIELD + ARRIVAL",
             "u_i = (q_i-e) dot major     v_i = (q_i-e) dot minor\n"
             "d_i = sqrt[(u_i/sqrt(a))^2 + (v_i sqrt(a))^2]\n"
             "t_arr,i = d_i / v + delta_i\n"
             "K_i(t) = exp[-(d_i/lambda(t))^beta(t)]\n"
             "C_i = sigmoid[(d_max-d_i)/w_cut]",
             "Distance, wavefront arrival, shape, and cutoff", CYAN),
            ("2  QP GENERATION DRIVE",
             "W_i(t) = sigmoid[(t-t_arr,i)/w_front]\n"
             "A(t) = Amax R(t) exp[-max(t-t_peak,0)/tau_decay]\n"
             "g_i(t) = G0 A(t) W_i(t) K_i(t) C_i eta_i",
             "A Google-calibrated proxy supplies QPs to each qubit", CYAN),
            ("3  QP DYNAMICS",
             "dx_i/dt = g_i(t) - s x_i - r x_i^2",
             "g: generation     s: trapping     r: recombination", ORANGE),
            ("4  QP -> T1 + OBSERVATION",
             "DeltaGamma1_i = (x_i/pi) sqrt(2 omega01 DeltaAl/hbar)\n"
             "1/T1_i = 1/T1_base + DeltaGamma1_i\n"
             "p_rad,i = 1 - exp(-DeltaGamma1_i tau_exp)\n"
             "p_obs,i = 1 - (1-p_base,i)(1-p_rad,i)",
             "This branch produces the response used for Google-data validation", ORANGE),
            ("5  T1/T2 -> PAULI CHANNEL",
             "1/T2_i = 1/(2 T1_i) + 1/Tphi\n"
             "a_i = exp(-dt/T2_i)     b_i = exp(-dt/T1_i)\n"
             "pX_i = pY_i = (1-b_i)/4\n"
             "pZ_i = (1-2a_i+b_i)/4\n"
             "pI_i = (1+2a_i+b_i)/4",
             "One I/X/Y/Z probability distribution per qubit and QEC round", PURPLE),
            ("6  SYNDROME -> GNN DATA",
             "X_frame(t) = X_frame(t-1) XOR X_fault(t)\n"
             "Z_frame(t) = Z_frame(t-1) XOR Z_fault(t)\n"
             "S_Z(t) = H_Z X_frame(t) mod 2\n"
             "S_X(t) = H_X Z_frame(t) mod 2\n"
             "D(t) = S(t) XOR S(t-1)",
             "Output: syndrome, detection events, and true epicenter labels", GREEN),
        ],
    },
    "ja": {
        "title": "QP-ODEシミュレータ：数式を含む全パイプライン",
        "subtitle": "Patelの5つのevent制御から、空間モデル、QP dynamics、qubit channel、syndrome生成まで",
        "axes_head": "入力 — PATELの5つの軸",
        "axes": [
            ("1  広がりの形", "円・楕円\nその他のprofile"),
            ("2  広がる速度", "見かけのwavefront\nspeed  v"),
            ("3  最大距離", "影響する範囲\nd_max"),
            ("4  EPICENTER", "発生位置\n(x0, y0)"),
            ("5  影響の強さ", "amplitude＋\n距離による減衰"),
        ],
        "panels": [
            ("1  空間FIELD＋到着時間",
             "u_i = (q_i-e) dot major     v_i = (q_i-e) dot minor\n"
             "d_i = sqrt[(u_i/sqrt(a))^2 + (v_i sqrt(a))^2]\n"
             "t_arr,i = d_i / v + delta_i\n"
             "K_i(t) = exp[-(d_i/lambda(t))^beta(t)]\n"
             "C_i = sigmoid[(d_max-d_i)/w_cut]",
             "距離、到着時間、空間形状、最大範囲を計算", CYAN),
            ("2  QP生成DRIVE",
             "W_i(t) = sigmoid[(t-t_arr,i)/w_front]\n"
             "A(t) = Amax R(t) exp[-max(t-t_peak,0)/tau_decay]\n"
             "g_i(t) = G0 A(t) W_i(t) K_i(t) C_i eta_i",
             "Google較正済みproxyから各qubitのQP生成率を作る", CYAN),
            ("3  QPの時間発展",
             "dx_i/dt = g_i(t) - s x_i - r x_i^2",
             "g：生成　　s：trapping　　r：recombination", ORANGE),
            ("4  QP -> T1＋観測確率",
             "DeltaGamma1_i = (x_i/pi) sqrt(2 omega01 DeltaAl/hbar)\n"
             "1/T1_i = 1/T1_base + DeltaGamma1_i\n"
             "p_rad,i = 1 - exp(-DeltaGamma1_i tau_exp)\n"
             "p_obs,i = 1 - (1-p_base,i)(1-p_rad,i)",
             "この分岐の応答確率をGoogle実データとの比較に使用", ORANGE),
            ("5  T1/T2 -> PAULI CHANNEL",
             "1/T2_i = 1/(2 T1_i) + 1/Tphi\n"
             "a_i = exp(-dt/T2_i)     b_i = exp(-dt/T1_i)\n"
             "pX_i = pY_i = (1-b_i)/4\n"
             "pZ_i = (1-2a_i+b_i)/4\n"
             "pI_i = (1+2a_i+b_i)/4",
             "qubit・QEC roundごとにI/X/Y/Z確率を生成", PURPLE),
            ("6  SYNDROME -> GNN DATA",
             "X_frame(t) = X_frame(t-1) XOR X_fault(t)\n"
             "Z_frame(t) = Z_frame(t-1) XOR Z_fault(t)\n"
             "S_Z(t) = H_Z X_frame(t) mod 2\n"
             "S_X(t) = H_X Z_frame(t) mod 2\n"
             "D(t) = S(t) XOR S(t-1)",
             "出力：syndrome、detection event、真のepicenter label", GREEN),
        ],
    },
}


def draw_math_box(ax, x, y, w, h, title, formula, note, color, lang):
    rounded(ax, (x, y), w, h, WHITE, color, 0.02, 2.2)
    head_h = 0.105
    ax.add_patch(FancyBboxPatch(
        (x, y + h - head_h), w, head_h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=color, edgecolor=color, transform=ax.transAxes,
    ))
    ax.text(x + w/2, y + h - head_h/2, title, transform=ax.transAxes,
            ha="center", va="center", fontsize=14.2, fontweight="bold", color=WHITE)
    lines = formula.count("\n") + 1
    formula_size = 11.2 if lines >= 5 else 12.0
    mono_font = fm.FontProperties(
        fname=fm.findfont(fm.FontProperties(family="DejaVu Sans Mono")),
        size=formula_size,
    )
    ax.text(x + 0.025, y + h - head_h - 0.045, formula, transform=ax.transAxes,
            ha="left", va="top", color=TEXT, fontproperties=mono_font,
            linespacing=1.55)
    ax.text(x + 0.025, y + 0.035, note, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10.4, color=color,
            fontweight="bold", linespacing=1.3)


def draw_math_pipeline(fig, lang: str) -> None:
    c = MATH_COPY[lang]
    fig.text(0.035, 0.965, c["title"], fontsize=30, fontweight="bold", color=NAVY, va="top")
    fig.text(0.035, 0.915, c["subtitle"], fontsize=15.5, color=MUTED, va="top")

    axes_ax = fig.add_axes([0.035, 0.745, 0.93, 0.12])
    axes_ax.set_axis_off()
    axes_ax.text(0, 1.08, c["axes_head"], transform=axes_ax.transAxes,
                 fontsize=14.5, fontweight="bold", color=BLUE, va="bottom")
    gap = 0.012
    w5 = (1 - 4*gap) / 5
    for i, (head, body) in enumerate(c["axes"]):
        x = i * (w5 + gap)
        rounded(axes_ax, (x, 0.02), w5, 0.90, "#EEF5FF", BLUE, 0.018, 1.5)
        axes_ax.text(x + w5/2, 0.64, head, transform=axes_ax.transAxes,
                     fontsize=12.5, fontweight="bold", color=BLUE,
                     ha="center", va="center")
        axes_ax.text(x + w5/2, 0.30, body, transform=axes_ax.transAxes,
                     fontsize=10.7, color=TEXT, ha="center", va="center",
                     linespacing=1.35)

    ax = fig.add_axes([0.035, 0.065, 0.93, 0.64])
    ax.set_axis_off()
    gap3 = 0.028
    w = (1 - 2*gap3) / 3
    h = 0.43
    top_y, bottom_y = 0.55, 0.02
    positions = [
        (0, top_y), (w + gap3, top_y), (2*(w + gap3), top_y),
        (2*(w + gap3), bottom_y), (w + gap3, bottom_y), (0, bottom_y),
    ]
    for panel_data, (x, y) in zip(c["panels"], positions):
        draw_math_box(ax, x, y, w, h, *panel_data, lang)

    arrow(ax, (w + 0.003, top_y + h/2), (w + gap3 - 0.003, top_y + h/2), CYAN, 2.5)
    arrow(ax, (2*w + gap3 + 0.003, top_y + h/2),
          (2*(w + gap3) - 0.003, top_y + h/2), ORANGE, 2.5)
    arrow(ax, (2*(w + gap3) + w/2, top_y - 0.005),
          (2*(w + gap3) + w/2, bottom_y + h + 0.005), ORANGE, 2.5)
    arrow(ax, (2*(w + gap3) - 0.003, bottom_y + h/2),
          (2*w + gap3 + 0.003, bottom_y + h/2), PURPLE, 2.5)
    arrow(ax, (w + gap3 - 0.003, bottom_y + h/2),
          (w + 0.003, bottom_y + h/2), GREEN, 2.5)


def draw_large_icon(ax, index: int, x: float, y: float, w: float, h: float, color: str) -> None:
    """Large, simple icon for each pipeline stage."""
    cx = x + w / 2
    if index == 0:
        rounded(ax, (cx - 0.18*w, y + 0.10*h), 0.36*w, 0.18*h, "#EEF5FF", BLUE, 0.01, 1.4)
        ax.plot(cx, y + 0.19*h, marker="*", ms=16, color=RED, transform=ax.transAxes, zorder=5)
        for dx in (-0.12, -0.06, 0.06, 0.12):
            ax.add_patch(Circle((cx + dx*w, y + 0.19*h), 0.009,
                                transform=ax.transAxes, facecolor=BLUE, edgecolor="none"))
    elif index == 1:
        for rr, alpha in [(0.085, 0.12), (0.058, 0.20), (0.030, 0.38)]:
            ax.add_patch(Circle((cx, y + 0.19*h), rr, transform=ax.transAxes,
                                facecolor=CYAN, edgecolor=CYAN, alpha=alpha))
    elif index == 2:
        xx = np.linspace(x + 0.16*w, x + 0.84*w, 100)
        u = (xx - xx.min()) / (xx.max() - xx.min())
        ax.plot(xx, y + 0.12*h + 0.15*h*np.exp(-4*u), color=CYAN, lw=2.8,
                transform=ax.transAxes)
        ax.plot(xx, y + 0.11*h + 0.12*h*u*np.exp(-2*u), color=ORANGE, lw=2.8,
                transform=ax.transAxes)
    elif index == 3:
        ax.text(cx - 0.12*w, y + 0.19*h, "T1", transform=ax.transAxes,
                color=BLUE, fontsize=22, fontweight="bold", ha="center", va="center")
        arrow(ax, (cx, y + 0.27*h), (cx, y + 0.11*h), RED, 2.6)
        ax.text(cx + 0.18*w, y + 0.19*h, "X  Y  Z", transform=ax.transAxes,
                color=RED, fontsize=17, fontweight="bold", ha="center", va="center")
    else:
        rng = np.random.default_rng(9)
        for row in range(4):
            for col in range(10):
                value = rng.integers(0, 2)
                ax.add_patch(Circle((x + (0.20 + 0.066*col)*w, y + (0.10 + 0.055*row)*h),
                                    0.0075, transform=ax.transAxes,
                                    facecolor=color if value else GRID, edgecolor="none"))


def draw_large_pipeline(fig, lang: str) -> None:
    c = LARGE_COPY[lang]
    fig.text(0.035, 0.955, c["title"], fontsize=34, fontweight="bold", color=NAVY, va="top")
    fig.text(0.035, 0.895, c["subtitle"], fontsize=19, color=MUTED, va="top")

    ax = fig.add_axes([0.035, 0.43, 0.93, 0.40])
    ax.set_axis_off()
    steps = c["steps"]
    gap = 0.018
    w = (1 - gap * 4) / 5
    for i, (head, body, color) in enumerate(steps):
        x = i * (w + gap)
        rounded(ax, (x, 0.03), w, 0.94, WHITE, color, 0.025, 2.5)
        ax.add_patch(FancyBboxPatch(
            (x, 0.74), w, 0.23,
            boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=color, edgecolor=color, transform=ax.transAxes,
        ))
        ax.text(x + w/2, 0.855, head, transform=ax.transAxes, color=WHITE,
                fontsize=15.5, fontweight="bold", ha="center", va="center")
        ax.text(x + w/2, 0.655, body, transform=ax.transAxes, color=TEXT,
                fontsize=14.0 if i != 2 else 13.2, ha="center", va="top",
                family="monospace" if i == 2 and lang == "en" else None,
                linespacing=1.55)
        draw_large_icon(ax, i, x, 0.03, w, 0.94, color)
        if i < 4:
            arrow(ax, (x + w + 0.002, 0.50), (x + w + gap - 0.002, 0.50),
                  steps[i + 1][2], 2.5)

    left = panel(fig, [0.035, 0.17, 0.55, 0.20], c["saved_head"], BLUE)
    left.text(0.045, 0.64, c["saved"], transform=left.transAxes, color=TEXT,
              fontsize=16.5, fontweight="bold", va="top", linespacing=1.60)

    right = panel(fig, [0.605, 0.17, 0.36, 0.20], c["status_head"], GREEN)
    right.add_patch(Circle((0.06, 0.66), 0.018, transform=right.transAxes,
                           facecolor=GREEN, edgecolor="none"))
    right.text(0.10, 0.69, c["status_good"], transform=right.transAxes,
               color=GREEN, fontsize=13.5, fontweight="bold", va="center")
    right.text(0.10, 0.55, c["status_good_body"], transform=right.transAxes,
               color=TEXT, fontsize=12.2, va="center")
    right.add_patch(Circle((0.06, 0.31), 0.018, transform=right.transAxes,
                           facecolor=ORANGE, edgecolor="none"))
    right.text(0.10, 0.34, c["status_need"], transform=right.transAxes,
               color=ORANGE, fontsize=13.5, fontweight="bold", va="center")
    right.text(0.10, 0.20, c["status_need_body"], transform=right.transAxes,
               color=TEXT, fontsize=12.2, va="center")

    footer = fig.add_axes([0.035, 0.055, 0.93, 0.075])
    footer.set_axis_off()
    rounded(footer, (0, 0.17), 1, 0.83, NAVY, NAVY, 0.02, 1.0)
    footer.text(0.025, 0.61, c["summary"], transform=footer.transAxes,
                color=WHITE, fontsize=15.5, fontweight="bold", va="center")


def make_figure(lang: str, output: Path) -> None:
    configure_font(lang)
    fig = plt.figure(figsize=(20, 11.25), facecolor=BG)
    draw_math_pipeline(fig, lang)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(output.with_suffix(".svg"), facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="infographic")
    args = parser.parse_args()
    out = Path(args.output_dir)
    make_figure("en", out / "qp_ode_pipeline_en")
    make_figure("ja", out / "qp_ode_pipeline_ja")
    print(out / "qp_ode_pipeline_en.png")
    print(out / "qp_ode_pipeline_en.svg")
    print(out / "qp_ode_pipeline_ja.png")
    print(out / "qp_ode_pipeline_ja.svg")


if __name__ == "__main__":
    main()
