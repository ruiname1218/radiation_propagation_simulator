#!/usr/bin/env python3
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

from stim_circuit_syndromes import (
    ROLE_DATA,
    ROLE_X_ANCILLA,
    ROLE_Z_ANCILLA,
    average_t1_over_rounds,
    build_stim_layout,
    collect_run_manifest,
    gate_slice_pauli_probabilities,
    generate_circuit_syndromes,
    gate_slice_durations_ms,
    inject_round_pauli_channels,
    inject_scheduled_gate_slice_pauli_channels,
    interpolate_inverse_t1,
    round_tick_counts,
    scheduled_gate_slice_pauli_probabilities,
    uses_fixed_hardware,
    uses_peak_matched_qp,
    validate_stim_config,
)
from generate_syndromes import t1_to_pauli_probabilities


STIM_AVAILABLE = importlib.util.find_spec("stim") is not None


def small_config() -> dict:
    return {
        "schema_version": 1,
        "backend": "stim_surface_code",
        "task": "surface_code:rotated_memory_z",
        "distance": 3,
        "rounds": 3,
        "round_duration_ms": 0.001,
        "start_time_ms": 0.0,
        "shots_per_event": 2,
        "layout": {
            "qubit_pitch_mm": 0.5,
            "rotation_degrees": 30.0,
            "center_mm": [1.0, -2.0],
        },
        "circuit_noise": {
            "after_clifford_depolarization": 0.0,
            "before_round_data_depolarization": 0.0,
            "before_measure_flip_probability": 0.0,
            "after_reset_flip_probability": 0.0,
        },
        "radiation_channel": {"targets": "all"},
        "decoder": {"enabled": False},
        "seed": 123,
    }


class StimConfigTests(unittest.TestCase):
    def test_invalid_round_duration_is_rejected(self):
        config = small_config()
        config["round_duration_ms"] = 0
        with self.assertRaisesRegex(ValueError, "round_duration_ms"):
            validate_stim_config(config)

    def test_inverse_t1_interpolates_relaxation_rate(self):
        t1 = np.asarray([[[10.0], [20.0]]])
        actual = interpolate_inverse_t1(t1, [0.0, 1.0], [0.5])
        # Linear interpolation of 1/T1 gives 0.075, hence T1=13.333...
        np.testing.assert_allclose(actual[0, 0, 0], 1 / 0.075)

    def test_round_channel_uses_integrated_inverse_t1(self):
        t1 = np.asarray([[[10.0], [20.0], [40.0]]])
        actual = average_t1_over_rounds(t1, [0.0, 1.0, 2.0], [0.0], 2.0)
        # Trapezoidal integral: ((.1+.05)/2 + (.05+.025)/2) / 2.
        expected_rate = (0.075 + 0.0375) / 2
        np.testing.assert_allclose(actual[0, 0, 0], 1 / expected_rate)

    def test_oracle_decoder_requires_explicit_opt_in(self):
        config = small_config()
        config["decoder"] = {"enabled": True, "mode": "oracle_event"}
        with self.assertRaisesRegex(ValueError, "allow_oracle"):
            validate_stim_config(config)
        config["decoder"]["allow_oracle"] = True
        validate_stim_config(config)

    def test_nonzero_depolarization_requires_t1_t2_exclusion_declaration(self):
        config = small_config()
        config["circuit_noise"]["after_clifford_depolarization"] = 0.001
        with self.assertRaisesRegex(ValueError, "counted twice"):
            validate_stim_config(config)
        config["noise_accounting"] = {
            "depolarizing_channels_exclude_t1_t2": True
        }
        validate_stim_config(config)

    def test_gate_slice_channels_compose_to_round_channel(self):
        t1 = np.asarray([[[20.0], [10.0]]], dtype=np.float32)
        counts = np.asarray([4, 8])
        sliced = gate_slice_pauli_probabilities(t1, 0.001, counts)
        whole = t1_to_pauli_probabilities(t1, 0.001)
        for round_index, count in enumerate(counts):
            px = sliced["x"][0, round_index, 0]
            py = sliced["y"][0, round_index, 0]
            pz = sliced["z"][0, round_index, 0]
            eigenvalues = np.asarray(
                [1 - 2 * (py + pz), 1 - 2 * (px + pz), 1 - 2 * (px + py)]
            ) ** int(count)
            expected = np.asarray(
                [
                    1 - 2 * (whole["y"][0, round_index, 0] + whole["z"][0, round_index, 0]),
                    1 - 2 * (whole["x"][0, round_index, 0] + whole["z"][0, round_index, 0]),
                    1 - 2 * (whole["x"][0, round_index, 0] + whole["y"][0, round_index, 0]),
                ]
            )
            np.testing.assert_allclose(eigenvalues, expected, rtol=2e-6, atol=2e-7)

    def test_explicit_gate_schedule_is_physical_time_and_not_uniform(self):
        config = json.loads(Path("stim_surface_code_config.json").read_text())
        validate_stim_config(config)
        counts = np.asarray([7, 7])
        durations = gate_slice_durations_ms(
            config["round_duration_ms"], counts, config["gate_schedule"]
        )
        np.testing.assert_allclose(durations.sum(axis=1), config["round_duration_ms"])
        self.assertFalse(np.allclose(durations[0], durations[0, 0]))

    def test_scheduled_channel_uses_measured_t2_and_optional_phase_twirl(self):
        t1 = np.full((1, 1, 2), 100.0, dtype=np.float32)
        t2 = np.full_like(t1, 80.0)
        durations = np.asarray([[0.0004, 0.0006]])
        shift = np.full_like(t1, 0.00025)
        channel = scheduled_gate_slice_pauli_probabilities(
            t1,
            durations,
            np.asarray([2]),
            round_t2_us=t2,
            round_frequency_shift_ghz=shift,
            include_coherent_phase_approximation=True,
        )
        self.assertEqual(channel["z"].shape, (1, 1, 2, 2))
        self.assertGreater(float(channel["phase_z_probability"].max()), 0.0)
        total = channel["i"] + channel["x"] + channel["y"] + channel["z"]
        np.testing.assert_allclose(total, 1.0, atol=2e-7)

    def test_round_tick_counts_follows_measure_reset_boundaries(self):
        class Instruction:
            def __init__(self, name):
                self.name = name

        class Circuit:
            def flattened(self):
                return iter(
                    Instruction(name)
                    for name in ["R", "TICK", "H", "TICK", "MR", "TICK", "CX", "TICK", "MR"]
                )

        np.testing.assert_array_equal(round_tick_counts(Circuit(), 2), [2, 2])

    def test_run_manifest_hashes_configs_and_sources(self):
        manifest = collect_run_manifest(
            Path("."),
            argv=["stim_circuit_syndromes.py", "--n-events", "1"],
            source_paths=[Path("stim_circuit_syndromes.py")],
            simulator_config={"seed": 11},
            stim_config={"seed": 22},
            template_circuit="TICK",
        )
        self.assertEqual(manifest["seeds"], {"simulation": 11, "syndrome": 22})
        self.assertIn("stim_circuit_syndromes.py", manifest["source_sha256"])
        self.assertEqual(len(manifest["template_circuit_sha256"]), 64)

    def test_peak_matched_qp_detection_is_explicit(self):
        self.assertFalse(uses_peak_matched_qp({}))
        self.assertTrue(
            uses_peak_matched_qp({"temporal_population": {"enabled": True}})
        )

    def test_fixed_hardware_requires_one_device_and_zero_drift(self):
        fixed = {
            "hardware_hierarchy": {
                "enabled": True,
                "mode": "fixed_device",
                "qubit_t1_log_sd": 0.1,
                "event_t1_log_sd": 0.0,
            }
        }
        self.assertTrue(uses_fixed_hardware(fixed))
        drifting = json.loads(json.dumps(fixed))
        drifting["hardware_hierarchy"]["event_t1_log_sd"] = 0.01
        self.assertFalse(uses_fixed_hardware(drifting))
        population = json.loads(json.dumps(fixed))
        population["hardware_hierarchy"]["mode"] = "device_population"
        self.assertFalse(uses_fixed_hardware(population))

    def test_long_recovery_stim_config_is_explicitly_round_boundary(self):
        config = json.loads(
            Path("stim_surface_code_long_recovery_50ms_config.json").read_text()
        )
        validate_stim_config(config)
        self.assertEqual(config["rounds"] * config["round_duration_ms"], 50.0)
        self.assertEqual(config["window_role"], "long_recovery")
        self.assertEqual(config["radiation_channel"]["timing"], "round_boundary")
        self.assertTrue(
            config["noise_accounting"]["depolarizing_channels_exclude_t1_t2"]
        )


@unittest.skipUnless(STIM_AVAILABLE, "Stim is not installed")
class StimCircuitTests(unittest.TestCase):
    def test_rotated_distance_three_layout_has_expected_roles(self):
        layout = build_stim_layout(small_config())
        self.assertEqual(len(layout.qubit_ids), 17)
        self.assertEqual(np.count_nonzero(layout.roles == ROLE_DATA), 9)
        self.assertEqual(np.count_nonzero(layout.roles == ROLE_X_ANCILLA), 4)
        self.assertEqual(np.count_nonzero(layout.roles == ROLE_Z_ANCILLA), 4)
        np.testing.assert_allclose(layout.physical_coords_mm.mean(axis=0), [1.0, -2.0])

    def test_one_certain_data_fault_reaches_real_stim_detectors(self):
        config = small_config()
        config["shots_per_event"] = 8
        layout = build_stim_layout(config)
        x = np.zeros((3, len(layout.qubit_ids)))
        y = np.zeros_like(x)
        z = np.zeros_like(x)
        data_column = int(np.flatnonzero(layout.roles == ROLE_DATA)[0])
        x[1, data_column] = 1.0
        circuit = inject_round_pauli_channels(
            layout.circuit, layout.qubit_ids, x, y, z
        )
        detectors, _ = circuit.compile_detector_sampler(seed=5).sample(
            shots=8, separate_observables=True
        )
        self.assertGreater(np.count_nonzero(detectors), 0)
        np.testing.assert_array_equal(detectors, np.broadcast_to(detectors[0], detectors.shape))

    def test_gate_slice_channel_is_after_gate_and_before_next_boundary(self):
        config = small_config()
        layout = build_stim_layout(config)
        counts = round_tick_counts(layout.circuit, config["rounds"])
        shape = (config["rounds"], int(counts.max()), len(layout.qubit_ids))
        x = np.zeros(shape)
        y = np.zeros(shape)
        z = np.zeros(shape)
        x[0, 0, 0] = 0.125
        annotated = inject_scheduled_gate_slice_pauli_channels(
            layout.circuit, layout.qubit_ids, x, y, z, counts
        )
        names = [instruction.name for instruction in annotated.flattened()]
        first_h = names.index("H")
        first_channel = names.index("PAULI_CHANNEL_1")
        next_tick = names.index("TICK", first_h + 1)
        self.assertLess(first_h, first_channel)
        self.assertLess(first_channel, next_tick)

    def test_end_to_end_output_has_detector_and_logical_axes(self):
        config = small_config()
        layout = build_stim_layout(config)
        source_time = np.asarray([-0.001, 0.0, 0.001, 0.002, 0.003])
        t1 = np.full((2, len(source_time), len(layout.qubit_ids)), 25.0)
        t1[1, :, 0] = 10.0
        result, metadata = generate_circuit_syndromes(
            t1, source_time, layout, config
        )
        self.assertEqual(
            result["detector_events"].shape,
            (2, 2, layout.circuit.num_detectors),
        )
        self.assertEqual(
            result["measurement_records"].shape,
            (2, 2, layout.circuit.num_measurements),
        )
        self.assertEqual(
            result["logical_observable_flips"].shape,
            (2, 2, layout.circuit.num_observables),
        )
        total = (
            result["pauli_i_probability"]
            + result["pauli_x_probability"]
            + result["pauli_y_probability"]
            + result["pauli_z_probability"]
        )
        np.testing.assert_allclose(total, 1.0, atol=1e-6)
        self.assertEqual(metadata["data_qubits"], 9)
        self.assertIn("first_annotated_circuit", metadata)

    def test_fixed_decoder_is_reused_without_event_oracle(self):
        config = small_config()
        config["circuit_noise"]["after_clifford_depolarization"] = 0.001
        config["noise_accounting"] = {
            "depolarizing_channels_exclude_t1_t2": True
        }
        config["decoder"] = {"enabled": True, "mode": "fixed_circuit"}
        layout = build_stim_layout(config)
        source_time = np.asarray([-0.001, 0.0, 0.001, 0.002, 0.003])
        t1 = np.full((2, len(source_time), len(layout.qubit_ids)), 25.0)
        result, metadata = generate_circuit_syndromes(
            t1, source_time, layout, config
        )
        self.assertEqual(result["decoder_predictions"].shape, (2, 2, 1))
        self.assertEqual(result["decoder_failures"].shape, (2, 2))
        self.assertEqual(metadata["decoder_mode"], "fixed_circuit")
        self.assertFalse(metadata["decoder_is_oracle"])
        self.assertTrue(metadata["fixed_decoder_includes_baseline_t1_t2"])
        self.assertEqual(metadata["decoder_baseline_reference"], "maximum_t1")


if __name__ == "__main__":
    unittest.main()
