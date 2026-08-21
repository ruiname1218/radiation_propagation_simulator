import unittest

import numpy as np

from analyze_fast import COORDS
from generate_syndromes import (
    checks_from_config,
    generate_syndromes,
    graph_repetition_checks,
    response_to_fault_probability,
    syndrome_from_faults,
)


class SyndromeGeneratorTests(unittest.TestCase):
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

    def test_end_to_end_generation_is_bounded_reproducible_and_well_shaped(self):
        coords = np.asarray([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        probabilities = np.zeros((2, 4, 3), dtype=float)
        probabilities[:, 1, 1] = 1.0
        baselines = np.zeros((2, 3), dtype=float)
        config = {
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
        }
        first, first_metadata = generate_syndromes(
            probabilities, baselines, coords, config, seed=12
        )
        second, _ = generate_syndromes(probabilities, baselines, coords, config, seed=12)
        np.testing.assert_array_equal(first["pauli_faults"], second["pauli_faults"])
        self.assertEqual(first["z_syndromes"].shape, (2, 4, 2))
        self.assertEqual(first["x_syndromes"].shape, (2, 4, 0))
        self.assertEqual(first_metadata["z_checks"], 2)
        self.assertTrue(np.isin(first["z_detection_events"], [0, 1]).all())

    def test_noncommuting_custom_css_checks_are_rejected(self):
        config = {
            "backend": "custom_css",
            "x_checks": [[0]],
            "z_checks": [[0]],
            "require_css_commutation": True,
        }
        with self.assertRaisesRegex(ValueError, "do not commute"):
            checks_from_config(config, np.asarray([[0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
