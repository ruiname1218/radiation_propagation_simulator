#!/usr/bin/env python3
"""Multi-seed leave-one-FAST-event-out wavefront simulator comparison."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_fast import COORDS
from analyze_wavefront import fit_wavefront
from evaluate_simulator_fidelity import raw_rmse_test
from simulate_events import deep_merge, load_config, simulate


COMMON_QUBITS = np.asarray([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 20, 21, 22, 25])


def candidate_grid() -> list[dict]:
    candidates = []
    for sources in (1, 2):
        for reflection in (False, True):
            for geometry in ("circular", "elliptical"):
                for law in ("ballistic", "diffusive"):
                    for front_label, front_override in (
                        (
                            "sharp",
                            {
                                "propagation": {"front_width_ms": [0.003, 0.06]},
                                "strength": {
                                    "prompt_fraction": [0.75, 0.98],
                                    "rise_time_ms": [0.02, 0.12],
                                },
                            },
                        ),
                        (
                            "broad",
                            {
                                "propagation": {"front_width_ms": [0.06, 0.18]},
                                "strength": {
                                    "prompt_fraction": [0.45, 0.80],
                                    "rise_time_ms": [0.08, 0.50],
                                },
                            },
                        ),
                    ):
                        name = f"{sources}source_{'reflection' if reflection else 'direct'}_{geometry}_{law}_{front_label}"
                        structural_override = {
                            "source_model": {"source_count_choices": [sources]},
                            "boundary_reflection": {"enabled": reflection},
                            "shape": {"geometry_choices": [geometry]},
                            "propagation": {"law_choices": [law]},
                        }
                        candidates.append(
                            {
                                "name": name,
                                "sources": sources,
                                "reflection": reflection,
                                "geometry": geometry,
                                "law": law,
                                "front_label": front_label,
                                "override": deep_merge(structural_override, front_override),
                            }
                        )
    return candidates


def crossing_time(time_ms: np.ndarray, probability: np.ndarray, target: float) -> float:
    eligible = np.flatnonzero((time_ms >= -0.2) & (probability >= target))
    if not len(eligible):
        return 1.8
    index = int(eligible[0])
    if index == 0 or probability[index] == probability[index - 1]:
        return float(time_ms[index])
    fraction = (target - probability[index - 1]) / (probability[index] - probability[index - 1])
    return float(time_ms[index - 1] + fraction * (time_ms[index] - time_ms[index - 1]))


def probability_features(probabilities: np.ndarray, time_ms: np.ndarray) -> dict[str, np.ndarray]:
    rows = {"arrival_shape": [], "rise_width": [], "apparent_speed": []}
    baseline_mask = time_ms < -0.1
    response_mask = (time_ms >= 0) & (time_ms <= 1.8)
    for event in probabilities:
        baseline = event[baseline_mask].mean(axis=0)
        ceiling = event[response_mask].max(axis=0)
        amplitude = np.maximum(ceiling - baseline, 1e-4)
        t25, t50, t75 = [], [], []
        for qubit in range(len(COORDS)):
            values = [
                crossing_time(time_ms, event[:, qubit], baseline[qubit] + level * amplitude[qubit])
                for level in (0.25, 0.50, 0.75)
            ]
            t25.append(values[0] * 1000)
            t50.append(values[1] * 1000)
            t75.append(values[2] * 1000)
        t50 = np.asarray(t50)
        width = np.maximum(np.asarray(t75) - np.asarray(t25), 3.0)
        selected_arrival = t50[COMMON_QUBITS]
        rows["arrival_shape"].append(selected_arrival - np.median(selected_arrival))
        rows["rise_width"].append(np.log(width[COMMON_QUBITS]))
        try:
            theta, _, _, _ = fit_wavefront(
                "circular",
                COORDS[COMMON_QUBITS],
                selected_arrival,
                np.full(len(COMMON_QUBITS), 50.0),
            )
            speed = 1000 / theta[3]
        except (ValueError, RuntimeError):
            speed = 1000.0
        rows["apparent_speed"].append([np.clip(speed, 0, 1000)])
    return {name: np.asarray(values) for name, values in rows.items()}


def real_features(arrival_path: Path) -> dict[str, np.ndarray]:
    table = pd.read_csv(arrival_path)
    rows = {"arrival_shape": [], "rise_width": [], "apparent_speed": []}
    for _, event in table.groupby("event", sort=True):
        event = event.set_index("qubit").loc[COMMON_QUBITS]
        arrival = event.t50_us.to_numpy()
        rows["arrival_shape"].append(arrival - np.median(arrival))
        rows["rise_width"].append(np.log(np.maximum(event.rise_width_us.to_numpy(), 3.0)))
        theta, _, _, _ = fit_wavefront(
            "circular", COORDS[COMMON_QUBITS], arrival, event.t50_sigma_us.to_numpy()
        )
        rows["apparent_speed"].append([np.clip(1000 / theta[3], 0, 1000)])
    return {name: np.asarray(values) for name, values in rows.items()}


def score_candidate(simulated: dict[str, np.ndarray], real: dict[str, np.ndarray], train: list[int]) -> tuple[float, dict[str, float]]:
    scales = {"arrival_shape": 100.0, "rise_width": 1.0, "apparent_speed": 20.0}
    scores = {}
    for group, scale in scales.items():
        check = raw_rmse_test(simulated[group], real[group][train], k=5)
        scores[group] = float(check.kth_neighbor_rmse.mean() / scale)
    return sum(scores.values()), scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="simulator_config.json")
    parser.add_argument("--profile", default="profiles/google_fast.json")
    parser.add_argument("--arrivals", default="analysis_results/qubit_arrival_times.csv")
    parser.add_argument("--output", default="wavefront_simulator_evaluation")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--events-per-candidate", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260815)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    real = real_features(Path(args.arrivals))
    base = load_config(Path(args.config), Path(args.profile))
    base["time"] = {"start_ms": -0.6, "end_ms": 2.001, "dt_ms": 0.003}
    base["n_events"] = args.events_per_candidate
    base["output"]["save_probabilities"] = True
    candidates = candidate_grid()

    candidate_rows, heldout_rows = [], []
    selection = Counter()
    for seed_index in range(args.seeds):
        simulated_by_candidate = {}
        for candidate_id, candidate in enumerate(candidates):
            config = deep_merge(base, candidate["override"])
            config["seed"] = args.seed + seed_index * 100 + candidate_id
            _, probabilities, time_ms, _, _ = simulate(config)
            assert probabilities is not None
            simulated_by_candidate[candidate_id] = probability_features(
                probabilities.astype(np.float32), time_ms
            )
        for heldout in range(3):
            train = [event for event in range(3) if event != heldout]
            scored = []
            for candidate_id, candidate in enumerate(candidates):
                score, components = score_candidate(
                    simulated_by_candidate[candidate_id], real, train
                )
                candidate_rows.append(
                    {
                        "seed_index": seed_index,
                        "heldout_event": heldout,
                        "candidate_id": candidate_id,
                        **{key: candidate[key] for key in ("name", "sources", "reflection", "geometry", "law", "front_label")},
                        "training_score": score,
                        **{f"training_{key}_score": value for key, value in components.items()},
                    }
                )
                scored.append((score, candidate_id))
            _, selected_id = min(scored)
            selected = candidates[selected_id]
            selection[selected["name"]] += 1
            for group in ("arrival_shape", "rise_width", "apparent_speed"):
                check = raw_rmse_test(
                    simulated_by_candidate[selected_id][group], real[group][[heldout]], k=5
                ).iloc[0]
                heldout_rows.append(
                    {
                        "seed_index": seed_index,
                        "heldout_event": heldout,
                        "selected_candidate": selected["name"],
                        "sources": selected["sources"],
                        "reflection": selected["reflection"],
                        "geometry": selected["geometry"],
                        "law": selected["law"],
                        "front_label": selected["front_label"],
                        "feature_group": group,
                        "nearest_rmse": check.nearest_rmse,
                        "kth_neighbor_rmse": check.kth_neighbor_rmse,
                        "outlier_percentile": check.outlier_percentile,
                        "outside_simulation_95pct": check.outside_simulation_95pct,
                    }
                )

    candidate_table = pd.DataFrame(candidate_rows)
    heldout = pd.DataFrame(heldout_rows)
    candidate_table.to_csv(output / "candidate_training_scores.csv", index=False)
    heldout.to_csv(output / "heldout_wavefront_results.csv", index=False)
    selection_table = pd.DataFrame(
        [{"candidate": name, "selected_folds": count} for name, count in selection.most_common()]
    )
    selection_table.to_csv(output / "selection_frequency.csv", index=False)
    summary = (
        heldout.groupby("feature_group")
        .agg(
            evaluations=("nearest_rmse", "size"),
            mean_nearest_rmse=("nearest_rmse", "mean"),
            median_nearest_rmse=("nearest_rmse", "median"),
            outside_95pct=("outside_simulation_95pct", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(output / "heldout_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    top = selection_table.head(8).iloc[::-1]
    axes[0].barh(top.candidate, top.selected_folds)
    axes[0].set(xlabel="selected LOEO folds", title="Model-selection stability")
    for group, values in heldout.groupby("feature_group"):
        axes[1].scatter(values.heldout_event + np.random.default_rng(0).normal(0, 0.03, len(values)), values.nearest_rmse, label=group, alpha=0.7)
    axes[1].set(xticks=[0, 1, 2], xlabel="held-out FAST event", ylabel="nearest RMSE", title="Held-out wavefront errors")
    axes[1].legend(frameon=False)
    fig.savefig(output / "wavefront_model_selection.png", dpi=180)
    plt.close(fig)

    report = {
        "evaluation": "multi-seed leave-one-FAST-event-out structural model selection",
        "seeds": args.seeds,
        "events_per_candidate": args.events_per_candidate,
        "candidate_count": len(candidates),
        "selection_frequency": dict(selection.most_common()),
        "heldout_summary": summary.to_dict(orient="records"),
        "limits": [
            "Only three FAST real events exist.",
            "Candidate parameter ranges were informed by prior inspection of these events.",
            "The reported speed is apparent qubit-response expansion speed, not phonon group velocity.",
            "MAIN spatial validation remains blocked by the 27-channel/26-coordinate mismatch.",
        ],
    }
    (output / "wavefront_evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(selection_table.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
