import unittest

import numpy as np

from analyze_fast import COORDS
from generate_syndromes import (
    checks_from_config,
    generate_syndromes,
    graph_repetition_checks,
    response_to_fault_probability,
    resample_to_qec_rounds,
    syndrome_from_faults,
    t1_to_pauli_probabilities,
    validate_syndrome_config,
)


class SyndromeGeneratorTests(unittest.TestCase):
    def test_t1_pauli_twirl_matches_relaxation_formula(self):
        t1_us = np.full((1, 2, 1), 100.0)
        channel = t1_to_pauli_probabilities(t1_us, 0.01)
        lambda_z = np.exp(-10.0 / 100.0)
        lambda_xy = np.exp(-10.0 / 200.0)
        expected_xy = (1.0 - lambda_z) / 4.0
        expected_z = (1.0 - 2.0 * lambda_xy + lambda_z) / 4.0
        np.testing.assert_allclose(channel["x"], expected_xy, rtol=1e-6)
        np.testing.assert_allclose(channel["y"], expected_xy, rtol=1e-6)
        np.testing.assert_allclose(channel["z"], expected_z, rtol=5e-5)
        np.testing.assert_allclose(channel["t2_us"], 200.0, rtol=1e-6)
        total = channel["i"] + channel["x"] + channel["y"] + channel["z"]
        np.testing.assert_allclose(total, 1.0, atol=1e-7)

    def test_t1_pauli_pure_dephasing_increases_z_probability(self):
        t1_us = np.full((1, 1, 1), 100.0)
        relaxation_only = t1_to_pauli_probabilities(t1_us, 0.01)
        with_dephasing = t1_to_pauli_probabilities(
            t1_us, 0.01, pure_dephasing_time_us=50.0
        )
        np.testing.assert_allclose(with_dephasing["t2_us"], 40.0, rtol=1e-6)
        self.assertGreater(
            float(with_dephasing["z"][0, 0, 0]),
            float(relaxation_only["z"][0, 0, 0]),
        )
        np.testing.assert_allclose(
            with_dephasing["x"], relaxation_only["x"], rtol=1e-7
        )

    def test_graph_repetition_proxy_uses_spatial_nearest_neighbours(self):
        checks, edges, check_coords = graph_repetition_checks(COORDS, 1.01)
        self.assertEqual(checks.shape, (35, 26))
        self.assertEqual(edges.shape, (35, 2))
        self.assertEqual(check_coords.shape, (35, 2))
        np.testing.assert_array_equal(checks.sum(axis=1), 2)
        distances = np.linalg.norm(COORDS[edges[:, 0]] - COORDS[edges[:, 1]], axis=1)
        np.testing.assert_allclose(distances, 1.0)

    def test_single_x_fault_creates_expected_persistent_repetition_syndrome(self):
        hz = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
        hx = np.zeros((0, 3), dtype=np.uint8)
        x_faults = np.zeros((1, 4, 3), dtype=bool)
        z_faults = np.zeros_like(x_faults)
        x_faults[0, 1, 0] = True
        result = syndrome_from_faults(x_faults, z_faults, hx, hz)
        expected_syndrome = np.asarray([[[0, 0], [1, 0], [1, 0], [1, 0]]], dtype=np.uint8)
        expected_detection = np.asarray([[[0, 0], [1, 0], [0, 0], [0, 0]]], dtype=np.uint8)
        np.testing.assert_array_equal(result["z_syndromes"], expected_syndrome)
        np.testing.assert_array_equal(result["z_detection_events"], expected_detection)

    def test_one_measurement_fault_creates_two_temporal_detection_events(self):
        x_faults = np.zeros((1, 4, 2), dtype=bool)
        z_faults = np.zeros_like(x_faults)
        hz = np.asarray([[1, 1]], dtype=np.uint8)
        hx = np.zeros((0, 2), dtype=np.uint8)
        measurement_flips = np.asarray([[[0], [1], [0], [0]]], dtype=bool)
        expected = np.asarray([[[0], [1], [1], [0]]], dtype=np.uint8)
        result = syndrome_from_faults(
            x_faults,
            z_faults,
            hx,
            hz,
            z_measurement_flips=measurement_flips,
        )
        np.testing.assert_array_equal(result["z_detection_events"], expected)

    def test_final_boundary_closes_a_persistent_syndrome(self):
        x_faults = np.zeros((1, 4, 2), dtype=bool)
        z_faults = np.zeros_like(x_faults)
        x_faults[0, 1, 0] = True
        result = syndrome_from_faults(
            x_faults,
            z_faults,
            np.zeros((0, 2), dtype=np.uint8),
            np.asarray([[1, 1]], dtype=np.uint8),
            include_final_boundary=True,
        )
        expected = np.asarray([[[0], [1], [0], [0], [1]]], dtype=np.uint8)
        np.testing.assert_array_equal(result["z_detection_events"], expected)

    def test_y_fault_activates_commuting_x_and_z_checks(self):
        hx = np.asarray([[1, 1]], dtype=np.uint8)
        hz = np.asarray([[1, 1]], dtype=np.uint8)
        x_faults = np.asarray([[[1, 0]]], dtype=bool)
        z_faults = np.asarray([[[1, 0]]], dtype=bool)
        result = syndrome_from_faults(x_faults, z_faults, hx, hz)
        self.assertEqual(int(result["x_syndromes"][0, 0, 0]), 1)
        self.assertEqual(int(result["z_syndromes"][0, 0, 0]), 1)

    def test_response_mapping_separates_qec_baseline_from_rrces_baseline(self):
        probabilities = np.asarray([[[0.2, 0.6]]], dtype=float)
        baselines = np.asarray([[0.2, 0.2]], dtype=float)
        config = {
            "fault_probability_model": {
                "baseline_probability": 0.01,
                "radiation_excess_scale": 0.5,
                "maximum_probability": 1.0,
            }
        }
        fault_probability, excess = response_to_fault_probability(
            probabilities, baselines, config
        )
        np.testing.assert_allclose(excess, [[[0.0, 0.4]]], atol=1e-7)
        np.testing.assert_allclose(fault_probability, [[[0.01, 0.208]]], atol=1e-7)

    def test_time_dependent_baseline_drift_is_not_a_radiation_fault(self):
        dynamic_baseline = np.asarray([[[0.20], [0.21], [0.20], [0.19]]])
        config = {
            "qec_round_duration_ms": 0.1,
            "fault_probability_model": {
                "baseline_rate_per_ms": -np.log(0.999) / 0.1,
                "radiation_excess_rate_per_ms": 1.0,
                "maximum_probability": 1.0,
            },
        }
        fault_probability, excess = response_to_fault_probability(
            dynamic_baseline,
            dynamic_baseline,
            config,
            round_duration_ms=0.1,
        )
        np.testing.assert_array_equal(excess, np.zeros_like(excess))
        np.testing.assert_allclose(fault_probability, 0.001, atol=1e-8)

    def test_fixed_qec_rounds_are_invariant_to_input_sampling_step(self):
        coarse_time = np.arange(0.0, 1.0, 0.1)
        fine_time = np.arange(0.0, 1.0, 0.02)
        coarse_probability = np.full((1, len(coarse_time), 2), 0.4)
        fine_probability = np.full((1, len(fine_time), 2), 0.4)
        coarse_baseline = np.full_like(coarse_probability, 0.2)
        fine_baseline = np.full_like(fine_probability, 0.2)
        coarse = resample_to_qec_rounds(
            coarse_probability, coarse_baseline, coarse_time, 0.1
        )
        fine = resample_to_qec_rounds(fine_probability, fine_baseline, fine_time, 0.1)
        np.testing.assert_allclose(coarse[0], fine[0])
        np.testing.assert_allclose(coarse[1], fine[1])
        np.testing.assert_allclose(coarse[2], fine[2])

    def test_qec_rounds_do_not_extrapolate_past_the_simulator_time_axis(self):
        time_ms = np.asarray([0.0, 0.3, 0.6, 0.9])
        probabilities = np.zeros((1, len(time_ms), 1))
        _, _, round_time_ms = resample_to_qec_rounds(
            probabilities, probabilities, time_ms, 0.2
        )
        np.testing.assert_allclose(round_time_ms, [0.0, 0.2, 0.4, 0.6, 0.8])
        self.assertLessEqual(float(round_time_ms[-1]), float(time_ms[-1]))

    def test_end_to_end_generation_is_bounded_reproducible_and_well_shaped(self):
        coords = np.asarray([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        probabilities = np.zeros((2, 4, 3), dtype=float)
        probabilities[:, 1, 1] = 1.0
        baselines = np.zeros_like(probabilities)
        config = {
            "schema_version": 2,
            "backend": "graph_repetition_proxy",
            "graph_maximum_edge_mm": 1.01,
            "data_error_model": "pauli_frame",
            "fault_probability_model": {
                "baseline_probability": 0.0,
                "radiation_excess_scale": 1.0,
                "maximum_probability": 1.0,
            },
            "pauli_probabilities": {"x": 1.0, "y": 0.0, "z": 0.0},
            "measurement_error_probability": 0.0,
            "measurement_error_radiation_scale": 0.0,
            "output": {"include_intermediate_arrays": False},
        }
        first, first_metadata = generate_syndromes(
            probabilities, baselines, coords, config, seed=12
        )
        second, _ = generate_syndromes(probabilities, baselines, coords, config, seed=12)
        np.testing.assert_array_equal(first["pauli_faults"], second["pauli_faults"])
        self.assertEqual(first["z_syndromes"].shape, (2, 4, 2))
        self.assertEqual(first["x_syndromes"].shape, (2, 4, 0))
        self.assertEqual(first_metadata["z_checks"], 2)
        self.assertEqual(first_metadata["detection_rounds_per_event"], 5)
        self.assertTrue(np.isin(first["z_detection_events"], [0, 1]).all())
        self.assertNotIn("response_excess", first)

    def test_t1_pauli_end_to_end_uses_dynamic_t1_and_returns_channel(self):
        coords = np.asarray([[0.0, 0.0], [0.0, 1.0]])
        probabilities = np.zeros((2, 4, 2), dtype=float)
        baselines = np.zeros_like(probabilities)
        t1_us = np.full_like(probabilities, 100.0)
        t1_us[:, 2, 1] = 5.0
        config = {
            "schema_version": 3,
            "backend": "graph_repetition_proxy",
            "graph_maximum_edge_mm": 1.01,
            "data_error_model": "pauli_frame",
            "qec_round_duration_ms": 0.01,
            "fault_probability_backend": "t1_pauli",
            "t1_pauli_model": {"pure_dephasing_time_us": 80.0},
            "measurement_error_probability": 0.0,
            "measurement_error_radiation_scale": 0.0,
            "output": {"include_intermediate_arrays": True},
        }
        first, metadata = generate_syndromes(
            probabilities,
            baselines,
            coords,
            config,
            seed=7,
            t1_us=t1_us,
        )
        second, _ = generate_syndromes(
            probabilities,
            baselines,
            coords,
            config,
            seed=7,
            t1_us=t1_us,
        )
        np.testing.assert_array_equal(first["pauli_faults"], second["pauli_faults"])
        self.assertEqual(metadata["fault_probability_backend"], "t1_pauli")
        self.assertEqual(metadata["schema_version"], 3)
        self.assertEqual(first["pauli_x_probability"].shape, probabilities.shape)
        self.assertGreater(
            float(first["fault_probability"][0, 2, 1]),
            float(first["fault_probability"][0, 1, 1]),
        )
        np.testing.assert_allclose(
            first["fault_probability"],
            first["pauli_x_probability"]
            + first["pauli_y_probability"]
            + first["pauli_z_probability"],
            atol=1e-7,
        )

    def test_t1_pauli_requires_schema_round_duration_and_t1_array(self):
        with self.assertRaisesRegex(ValueError, "schema_version 3"):
            validate_syndrome_config(
                {"fault_probability_backend": "t1_pauli", "qec_round_duration_ms": 0.01},
                2,
            )
        config = {
            "schema_version": 3,
            "fault_probability_backend": "t1_pauli",
            "qec_round_duration_ms": 0.01,
            "backend": "graph_repetition_proxy",
            "graph_maximum_edge_mm": 1.01,
        }
        with self.assertRaisesRegex(ValueError, "requires the simulator t1_us"):
            generate_syndromes(
                np.zeros((1, 2, 2)),
                np.zeros((1, 2, 2)),
                np.asarray([[0.0, 0.0], [0.0, 1.0]]),
                config,
            )

    def test_noncommuting_custom_css_checks_are_rejected(self):
        config = {
            "backend": "custom_css",
            "x_checks": [[0]],
            "z_checks": [[0]],
            "require_css_commutation": True,
        }
        with self.assertRaisesRegex(ValueError, "do not commute"):
            checks_from_config(config, np.asarray([[0.0, 0.0]]))

    def test_css_commutation_check_cannot_be_disabled(self):
        config = {
            "backend": "custom_css",
            "x_checks": [[0]],
            "z_checks": [[0]],
            "require_css_commutation": False,
        }
        with self.assertRaisesRegex(ValueError, "cannot be disabled"):
            checks_from_config(config, np.asarray([[0.0, 0.0]]))

    def test_unknown_configuration_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown syndrome configuration"):
            validate_syndrome_config({"qec_round_duraton_ms": 0.1}, 2)

    def test_schema_v2_rejects_static_baseline_by_default(self):
        config = {
            "schema_version": 2,
            "backend": "graph_repetition_proxy",
            "graph_maximum_edge_mm": 1.01,
        }
        probabilities = np.zeros((1, 2, 2))
        with self.assertRaisesRegex(ValueError, "time-dependent baseline_probabilities"):
            generate_syndromes(
                probabilities,
                np.zeros((1, 2)),
                np.asarray([[0.0, 0.0], [0.0, 1.0]]),
                config,
            )


if __name__ == "__main__":
    unittest.main()
