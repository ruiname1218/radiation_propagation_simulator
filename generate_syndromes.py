#!/usr/bin/env python3
"""Generate stabilizer syndromes and detection events from simulator probabilities.

The radiation simulator models measured relaxation/error responses.  This module is
an explicit observation layer: it maps the excess response to per-round Pauli-fault
probabilities, evolves a Pauli frame, measures configurable CSS checks, and adds
optional stabilizer-measurement faults.  The mapping parameters are phenomenological
and require syndrome-data calibration before quantitative use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PAULI_I = 0
PAULI_X = 1
PAULI_Y = 2
PAULI_Z = 3


def graph_repetition_checks(
    coords: np.ndarray, maximum_edge_mm: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return pair-parity Z checks for all spatial graph edges within a cutoff."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
        raise ValueError("data-qubit coordinates must have finite shape (n_data, 2)")
    if not np.isfinite(maximum_edge_mm) or maximum_edge_mm <= 0:
        raise ValueError("graph maximum_edge_mm must be strictly positive")
    distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    edges = np.argwhere(np.triu((distance > 0) & (distance <= maximum_edge_mm), 1))
    if len(edges) == 0:
        raise ValueError("graph cutoff produced no parity checks")
    checks = np.zeros((len(edges), len(coords)), dtype=np.uint8)
    checks[np.arange(len(edges))[:, None], edges] = 1
    check_coords = coords[edges].mean(axis=1).astype(np.float32)
    return checks, edges.astype(np.int32), check_coords


def _supports_to_matrix(supports: list[list[int]], n_data: int, name: str) -> np.ndarray:
    matrix = np.zeros((len(supports), n_data), dtype=np.uint8)
    for check, support in enumerate(supports):
        if not support:
            raise ValueError(f"{name} check {check} has empty support")
        indices = np.asarray(support, dtype=int)
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"{name} check {check} contains duplicate data qubits")
        if np.any(indices < 0) or np.any(indices >= n_data):
            raise ValueError(f"{name} check {check} references an invalid data qubit")
        matrix[check, indices] = 1
    return matrix


def _check_coordinates(matrix: np.ndarray, coords: np.ndarray) -> np.ndarray:
    if len(matrix) == 0:
        return np.empty((0, 2), dtype=np.float32)
    weights = matrix.sum(axis=1, keepdims=True)
    return ((matrix @ coords) / weights).astype(np.float32)


def checks_from_config(
    config: dict, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct Hx/Hz and check coordinates from a syndrome configuration."""
    n_data = len(coords)
    backend = config.get("backend", "graph_repetition_proxy")
    if backend == "graph_repetition_proxy":
        hz, edges, z_coords = graph_repetition_checks(
            coords, float(config.get("graph_maximum_edge_mm", 1.01))
        )
        hx = np.zeros((0, n_data), dtype=np.uint8)
        x_coords = np.empty((0, 2), dtype=np.float32)
    elif backend == "custom_css":
        hx = _supports_to_matrix(config.get("x_checks", []), n_data, "X")
        hz = _supports_to_matrix(config.get("z_checks", []), n_data, "Z")
        if len(hx) + len(hz) == 0:
            raise ValueError("custom_css requires at least one X or Z check")
        edges = np.empty((0, 2), dtype=np.int32)
        x_coords = _check_coordinates(hx, coords)
        z_coords = _check_coordinates(hz, coords)
    else:
        raise ValueError(f"unsupported syndrome backend: {backend!r}")

    if config.get("require_css_commutation", True) and len(hx) and len(hz):
        if np.any((hx.astype(np.int16) @ hz.astype(np.int16).T) % 2):
            raise ValueError("X and Z check matrices do not commute over GF(2)")
    return hx, hz, x_coords, z_coords, edges


def _validate_probability(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def validate_syndrome_config(config: dict, n_data: int) -> None:
    if not isinstance(n_data, int) or n_data <= 0:
        raise ValueError("n_data must be a positive integer")
    error_model = config.get("data_error_model", "pauli_frame")
    if error_model not in {"pauli_frame", "round_independent"}:
        raise ValueError("data_error_model must be 'pauli_frame' or 'round_independent'")

    fault = config.get("fault_probability_model", {})
    baseline = _validate_probability(
        "fault_probability_model.baseline_probability",
        fault.get("baseline_probability", 0.001),
    )
    maximum = _validate_probability(
        "fault_probability_model.maximum_probability",
        fault.get("maximum_probability", 0.25),
    )
    if maximum < baseline:
        raise ValueError("fault maximum_probability cannot be below baseline_probability")
    scale = float(fault.get("radiation_excess_scale", 0.05))
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("fault radiation_excess_scale must be finite and non-negative")

    pauli = config.get("pauli_probabilities", {"x": 1.0, "y": 0.0, "z": 0.0})
    pauli_values = np.asarray([pauli.get(key, 0.0) for key in ("x", "y", "z")], dtype=float)
    if (
        not np.isfinite(pauli_values).all()
        or np.any(pauli_values < 0)
        or not np.isclose(pauli_values.sum(), 1.0)
    ):
        raise ValueError("conditional X/Y/Z Pauli probabilities must be non-negative and sum to 1")

    _validate_probability(
        "measurement_error_probability", config.get("measurement_error_probability", 0.001)
    )
    measurement_scale = float(config.get("measurement_error_radiation_scale", 0.0))
    if not np.isfinite(measurement_scale) or measurement_scale < 0:
        raise ValueError(
            "measurement_error_radiation_scale must be finite and non-negative"
        )


def response_to_fault_probability(
    probabilities: np.ndarray, baselines: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Map RReCS response excess to a configurable QEC-round fault probability."""
    probabilities = np.asarray(probabilities, dtype=float)
    baselines = np.asarray(baselines, dtype=float)
    if probabilities.ndim != 3:
        raise ValueError("probabilities must have shape (event, round, data_qubit)")
    if baselines.shape != (probabilities.shape[0], probabilities.shape[2]):
        raise ValueError("baselines must have shape (event, data_qubit)")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    if not np.isfinite(baselines).all() or np.any((baselines < 0) | (baselines > 1)):
        raise ValueError("baselines must be finite and lie in [0, 1]")

    fault = config.get("fault_probability_model", {})
    baseline_probability = float(fault.get("baseline_probability", 0.001))
    radiation_scale = float(fault.get("radiation_excess_scale", 0.05))
    maximum_probability = float(fault.get("maximum_probability", 0.25))
    response_excess = np.maximum(probabilities - baselines[:, None, :], 0.0)
    radiation_probability = np.clip(radiation_scale * response_excess, 0.0, 1.0)
    fault_probability = 1 - (1 - baseline_probability) * (1 - radiation_probability)
    return (
        np.clip(fault_probability, 0.0, maximum_probability).astype(np.float32),
        response_excess.astype(np.float32),
    )


def sample_pauli_faults(
    rng: np.random.Generator, fault_probability: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample conditional Pauli labels and return X/Z components."""
    pauli = config.get("pauli_probabilities", {"x": 1.0, "y": 0.0, "z": 0.0})
    conditional = np.asarray([pauli.get(key, 0.0) for key in ("x", "y", "z")], dtype=float)
    faults = rng.random(fault_probability.shape) < fault_probability
    labels = np.zeros(fault_probability.shape, dtype=np.uint8)
    draws = rng.random(fault_probability.shape)
    x_boundary = conditional[0]
    y_boundary = conditional[0] + conditional[1]
    labels[faults & (draws < x_boundary)] = PAULI_X
    labels[faults & (draws >= x_boundary) & (draws < y_boundary)] = PAULI_Y
    labels[faults & (draws >= y_boundary)] = PAULI_Z
    x_faults = (labels == PAULI_X) | (labels == PAULI_Y)
    z_faults = (labels == PAULI_Z) | (labels == PAULI_Y)
    return labels, x_faults, z_faults


def _syndrome(frame: np.ndarray, checks: np.ndarray) -> np.ndarray:
    return (
        np.matmul(frame.astype(np.int16), checks.astype(np.int16).T) % 2
    ).astype(np.uint8)


def detection_events(syndrome: np.ndarray) -> np.ndarray:
    """Temporal syndrome differences, assuming an initial all-zero syndrome."""
    syndrome = np.asarray(syndrome, dtype=np.uint8)
    if syndrome.ndim != 3 or syndrome.shape[1] == 0:
        raise ValueError("syndrome must have non-empty shape (event, round, check)")
    detection = np.empty_like(syndrome)
    detection[:, 0] = syndrome[:, 0]
    detection[:, 1:] = syndrome[:, 1:] ^ syndrome[:, :-1]
    return detection


def syndrome_from_faults(
    x_faults: np.ndarray,
    z_faults: np.ndarray,
    hx: np.ndarray,
    hz: np.ndarray,
    *,
    data_error_model: str = "pauli_frame",
    x_measurement_flips: np.ndarray | None = None,
    z_measurement_flips: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Low-level deterministic CSS syndrome calculation used by tests and tooling."""
    x_faults = np.asarray(x_faults, dtype=bool)
    z_faults = np.asarray(z_faults, dtype=bool)
    if x_faults.shape != z_faults.shape or x_faults.ndim != 3:
        raise ValueError("X and Z faults must share shape (event, round, data_qubit)")
    if hx.shape[1] != x_faults.shape[2] or hz.shape[1] != x_faults.shape[2]:
        raise ValueError("check matrices and fault arrays disagree on data-qubit count")
    if data_error_model == "pauli_frame":
        x_frame = np.logical_xor.accumulate(x_faults, axis=1)
        z_frame = np.logical_xor.accumulate(z_faults, axis=1)
    elif data_error_model == "round_independent":
        x_frame, z_frame = x_faults, z_faults
    else:
        raise ValueError("unsupported data_error_model")

    # Z checks detect X components; X checks detect Z components.
    ideal_z = _syndrome(x_frame, hz)
    ideal_x = _syndrome(z_frame, hx)
    if z_measurement_flips is None:
        z_measurement_flips = np.zeros_like(ideal_z, dtype=bool)
    if x_measurement_flips is None:
        x_measurement_flips = np.zeros_like(ideal_x, dtype=bool)
    if z_measurement_flips.shape != ideal_z.shape or x_measurement_flips.shape != ideal_x.shape:
        raise ValueError("measurement-flip arrays must match their syndrome arrays")
    measured_z = ideal_z ^ np.asarray(z_measurement_flips, dtype=np.uint8)
    measured_x = ideal_x ^ np.asarray(x_measurement_flips, dtype=np.uint8)
    return {
        "x_data_frame": x_frame.astype(np.uint8),
        "z_data_frame": z_frame.astype(np.uint8),
        "ideal_x_syndromes": ideal_x,
        "ideal_z_syndromes": ideal_z,
        "x_syndromes": measured_x,
        "z_syndromes": measured_z,
        "x_detection_events": detection_events(measured_x),
        "z_detection_events": detection_events(measured_z),
        "x_measurement_flips": np.asarray(x_measurement_flips, dtype=np.uint8),
        "z_measurement_flips": np.asarray(z_measurement_flips, dtype=np.uint8),
    }


def _check_excess(response_excess: np.ndarray, checks: np.ndarray) -> np.ndarray:
    if len(checks) == 0:
        return np.empty((*response_excess.shape[:2], 0), dtype=np.float32)
    weights = checks.sum(axis=1)
    return (np.matmul(response_excess, checks.T) / weights).astype(np.float32)


def generate_syndromes(
    probabilities: np.ndarray,
    baselines: np.ndarray,
    coords: np.ndarray,
    config: dict,
    *,
    seed: int | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Generate Pauli faults, stabilizer measurements, and detection events."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (data_qubit, 2)")
    validate_syndrome_config(config, len(coords))
    hx, hz, x_check_coords, z_check_coords, graph_edges = checks_from_config(config, coords)
    fault_probability, response_excess = response_to_fault_probability(
        probabilities, baselines, config
    )
    rng = np.random.default_rng(config.get("seed", 0) if seed is None else seed)
    pauli_faults, x_faults, z_faults = sample_pauli_faults(rng, fault_probability, config)

    measurement_baseline = float(config.get("measurement_error_probability", 0.001))
    measurement_scale = float(config.get("measurement_error_radiation_scale", 0.0))

    def measurement_probability(checks: np.ndarray) -> np.ndarray:
        exposure = _check_excess(response_excess, checks)
        radiation = np.clip(measurement_scale * exposure, 0.0, 1.0)
        return (1 - (1 - measurement_baseline) * (1 - radiation)).astype(np.float32)

    x_measurement_probability = measurement_probability(hx)
    z_measurement_probability = measurement_probability(hz)
    x_measurement_flips = rng.random(x_measurement_probability.shape) < x_measurement_probability
    z_measurement_flips = rng.random(z_measurement_probability.shape) < z_measurement_probability
    result = syndrome_from_faults(
        x_faults,
        z_faults,
        hx,
        hz,
        data_error_model=config.get("data_error_model", "pauli_frame"),
        x_measurement_flips=x_measurement_flips,
        z_measurement_flips=z_measurement_flips,
    )
    result.update(
        {
            "fault_probability": fault_probability,
            "response_excess": response_excess,
            "pauli_faults": pauli_faults,
            "x_faults": x_faults.astype(np.uint8),
            "z_faults": z_faults.astype(np.uint8),
            "x_checks": hx,
            "z_checks": hz,
            "data_coords": coords.astype(np.float32),
            "x_check_coords": x_check_coords,
            "z_check_coords": z_check_coords,
            "graph_edges": graph_edges,
            "x_measurement_error_probability": x_measurement_probability,
            "z_measurement_error_probability": z_measurement_probability,
        }
    )
    backend = config.get("backend", "graph_repetition_proxy")
    warnings = [
        "The RReCS response-to-Pauli mapping is phenomenological and is not calibrated to syndrome data.",
        "One simulator time sample is treated as one abstract QEC round; circuit scheduling and leakage are not modeled.",
        "Decoder performance from these data is a stress-test result, not a hardware logical-error prediction.",
    ]
    if backend == "graph_repetition_proxy":
        warnings.append(
            "graph_repetition_proxy measures spatial pair parity on the 26-qubit graph; it is not a Google surface-code layout."
        )
    metadata = {
        "schema_version": 1,
        "backend": backend,
        "seed": int(config.get("seed", 0) if seed is None else seed),
        "events": int(probabilities.shape[0]),
        "rounds_per_event": int(probabilities.shape[1]),
        "data_qubits": int(probabilities.shape[2]),
        "x_checks": int(len(hx)),
        "z_checks": int(len(hz)),
        "data_error_model": config.get("data_error_model", "pauli_frame"),
        "mean_fault_probability": float(fault_probability.mean()),
        "sampled_fault_fraction": float((pauli_faults != PAULI_I).mean()),
        "x_detection_event_fraction": (
            float(result["x_detection_events"].mean()) if len(hx) else None
        ),
        "z_detection_event_fraction": (
            float(result["z_detection_events"].mean()) if len(hz) else None
        ),
        "pauli_label_encoding": {"I": PAULI_I, "X": PAULI_X, "Y": PAULI_Y, "Z": PAULI_Z},
        "configuration": config,
        "warnings": warnings,
    }
    return result, metadata


def save_syndrome_output(output: Path, result: dict[str, np.ndarray], metadata: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "syndrome_events.npz", **result)
    (output / "syndrome_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", default="simulation_results/simulated_events.npz")
    parser.add_argument("--config", default="syndrome_config.json")
    parser.add_argument("--output", default="syndrome_results")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    archive = np.load(args.simulation)
    required = {"probabilities", "baselines", "coords", "time_ms"}
    missing = required - set(archive.files)
    if missing:
        raise ValueError(
            f"simulation archive is missing {sorted(missing)}; rerun simulate_events.py "
            "with --syndrome-config or enable output.save_probabilities"
        )
    config = json.loads(Path(args.config).read_text())
    result, metadata = generate_syndromes(
        archive["probabilities"], archive["baselines"], archive["coords"], config, seed=args.seed
    )
    result["time_ms"] = archive["time_ms"].astype(np.float32)
    metadata["source_simulation"] = str(args.simulation)
    metadata["round_mapping"] = "one simulator sample per abstract QEC round"
    metadata["simulator_time_step_ms"] = float(np.median(np.diff(archive["time_ms"])))
    save_syndrome_output(Path(args.output), result, metadata)
    print(
        f"generated {metadata['events']} events x {metadata['rounds_per_event']} rounds; "
        f"X checks={metadata['x_checks']}, Z checks={metadata['z_checks']}"
    )
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
