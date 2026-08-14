#!/usr/bin/env python3
import json
import unittest
from pathlib import Path

import numpy as np

from analyze_fast import COORDS
from simulate_events import (
    elliptical_distance,
    event_probability,
    load_config,
    simulate,
    spatial_covariance,
)


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("simulator_config.json").read_text())

    def test_distance_is_circular_at_unit_axis_ratio(self):
        center = np.asarray([5.0, 6.0])
        actual = elliptical_distance(COORDS, center, 1.0, 73.0)
        expected = np.linalg.norm(COORDS - center, axis=1)
        np.testing.assert_allclose(actual, expected)

    def test_probability_bounds_and_pre_event_baseline(self):
        parameters = {
            "epicenter_row": 5.0, "epicenter_col": 6.0,
            "axis_ratio": 1.0, "angle_degrees": 0.0,
            "propagation_law": "ballistic", "apparent_speed_m_per_s": 20.0,
            "front_width_ms": 0.05, "maximum_amplitude": 0.9,
            "prompt_fraction": 0.5,
            "rise_time_ms": 0.2, "peak_time_ms": 1.0, "decay_time_ms": 27.0,
            "initial_lambda_mm": 2.5, "maximum_lambda_mm": 5.0,
            "spread_time_ms": 0.5, "initial_beta": 2.0, "late_beta": 1.2,
            "beta_transition_ms": 5.0, "maximum_distance_mm": 8.0,
            "cutoff_width_mm": 0.2, "baseline_drift_fraction": 0.0,
        }
        time = np.asarray([-1.0, 0.0, 1.0, 20.0])
        baseline = np.full(len(COORDS), 0.1)
        probability = event_probability(time, parameters, baseline, np.ones(len(COORDS)))
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))
        np.testing.assert_allclose(probability[0], baseline)
        self.assertGreater(probability[2].mean(), probability[0].mean())

    def test_target_peak_fraction_is_respected(self):
        parameters = {
            "epicenter_row": 5.0, "epicenter_col": 6.0,
            "axis_ratio": 1.0, "angle_degrees": 0.0,
            "propagation_law": "ballistic", "apparent_speed_m_per_s": 30.0,
            "front_width_ms": 0.05, "maximum_amplitude": 0.9,
            "prompt_fraction": 0.9, "target_peak_error_fraction": 0.6,
            "rise_time_ms": 0.2, "peak_time_ms": 0.5, "decay_time_ms": 20.0,
            "initial_lambda_mm": 2.5, "maximum_lambda_mm": 5.0,
            "spread_time_ms": 0.5, "initial_beta": 2.0, "late_beta": 1.2,
            "beta_transition_ms": 5.0, "maximum_distance_mm": 8.0,
            "cutoff_width_mm": 0.2, "baseline_drift_fraction": 0.0,
        }
        time = np.arange(-1.0, 5.0, 0.1)
        baseline = np.full(len(COORDS), 0.2)
        probability = event_probability(time, parameters, baseline, np.ones(len(COORDS)))
        early = (time >= 0) & (time < 5)
        self.assertAlmostEqual(probability[early].mean(axis=1).max(), 0.6, places=5)

    def test_second_source_and_reflection_preserve_probability_bounds(self):
        parameters = {
            "epicenter_row": 5.0, "epicenter_col": 6.0,
            "secondary_epicenter_row": 3.0, "secondary_epicenter_col": 8.0,
            "source_count": 2, "secondary_source_strength": 0.5,
            "reflection_enabled": True, "reflection_coefficient": 0.2,
            "reflection_boundary_margin_mm": 0.5,
            "axis_ratio": 1.5, "angle_degrees": 30.0,
            "propagation_law": "diffusive", "apparent_speed_m_per_s": np.nan,
            "diffusion_coefficient_mm2_per_ms": 10.0,
            "front_width_ms": 0.03, "maximum_amplitude": 0.9,
            "prompt_fraction": 0.8, "rise_time_ms": 0.1,
            "peak_time_ms": 0.5, "decay_time_ms": 20.0,
            "initial_lambda_mm": 2.0, "maximum_lambda_mm": 5.0,
            "spread_time_ms": 0.5, "initial_beta": 2.0, "late_beta": 1.2,
            "beta_transition_ms": 5.0, "maximum_distance_mm": 9.0,
            "cutoff_width_mm": 0.2, "baseline_drift_fraction": 0.0,
        }
        time = np.arange(-0.2, 1.0, 0.01)
        probability = event_probability(
            time, parameters, np.full(len(COORDS), 0.1), np.ones(len(COORDS))
        )
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))
        self.assertGreater(probability[time >= 0].mean(), probability[time < 0].mean())

    def test_seed_is_reproducible_and_schema_matches_fast(self):
        config = json.loads(json.dumps(self.config))
        config["n_events"] = 2
        config["time"] = {"start_ms": -0.03, "end_ms": 0.06, "dt_ms": 0.003}
        first = simulate(config)
        second = simulate(config)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[0].shape, (2, 30, 26))
        self.assertEqual(first[4].shape, (2, 26))
        self.assertEqual(len(first[3]), 2)

    def test_spatial_covariance_is_symmetric_positive_semidefinite(self):
        covariance = spatial_covariance(COORDS, 0.4, 1.2)
        np.testing.assert_allclose(covariance, covariance.T)
        self.assertGreater(np.linalg.eigvalsh(covariance).min(), 0)

    def test_device_profile_overrides_generic_config(self):
        config = load_config(Path("simulator_config.json"), Path("profiles/google_fast.json"))
        self.assertEqual(config["profile_name"], "google_fast_phenomenological")
        self.assertEqual(config["strength"]["prompt_fraction"], [0.45, 0.8])


if __name__ == "__main__":
    unittest.main()
