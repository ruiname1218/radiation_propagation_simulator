#!/usr/bin/env python3
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analyze_fast import COORDS
from simulate_events import (
    elliptical_distance,
    event_probability,
    load_config,
    quadratic_coordinate_field,
    sample_low_rank_spatial_field,
    simulate,
    spatial_covariance,
    validate_config,
)
from validate_simulator import propagation_recovery_fields


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("simulator_config.json").read_text())

    @staticmethod
    def _base_parameters():
        return {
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

    def test_distance_is_circular_at_unit_axis_ratio(self):
        center = np.asarray([5.0, 6.0])
        actual = elliptical_distance(COORDS, center, 1.0, 73.0)
        expected = np.linalg.norm(COORDS - center, axis=1)
        np.testing.assert_allclose(actual, expected)

    def test_probability_bounds_and_pre_event_baseline(self):
        parameters = self._base_parameters()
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

    def test_target_peak_uses_final_curve_with_drift_and_spatial_evolution(self):
        parameters = {
            "epicenter_row": 5.0, "epicenter_col": 6.0,
            "secondary_epicenter_row": 3.0, "secondary_epicenter_col": 8.0,
            "source_count": 2, "secondary_source_strength": 0.6,
            "reflection_enabled": True, "reflection_coefficient": 0.2,
            "reflection_boundary_margin_mm": 0.5,
            "axis_ratio": 1.7, "angle_degrees": 30.0,
            "propagation_law": "ballistic", "apparent_speed_m_per_s": 18.0,
            "front_width_ms": 0.05, "maximum_amplitude": 0.85,
            "prompt_fraction": 0.8, "target_peak_error_fraction": 0.6,
            "rise_time_ms": 0.12, "peak_time_ms": 0.6, "decay_time_ms": 20.0,
            "initial_lambda_mm": 1.5, "maximum_lambda_mm": 5.5,
            "spread_time_ms": 1.5, "initial_beta": 2.2, "late_beta": 0.9,
            "beta_transition_ms": 3.0, "maximum_distance_mm": 9.0,
            "cutoff_width_mm": 0.25, "baseline_drift_fraction": 0.08,
        }
        time = np.arange(-20.0, 10.0, 0.1)
        baseline = np.linspace(0.15, 0.25, len(COORDS))
        sensitivity = np.linspace(0.7, 1.3, len(COORDS))
        residual = np.sin(time[:, None] / 2) * np.linspace(-0.2, 0.2, len(COORDS))
        probability = event_probability(
            time, parameters, baseline, sensitivity, residual=residual
        )
        early = (time >= 0) & (time < 5)
        self.assertAlmostEqual(probability[early].mean(axis=1).max(), 0.6, places=5)

    def test_zero_peak_time_is_a_finite_prompt_response(self):
        parameters = self._base_parameters()
        parameters["peak_time_ms"] = 0.0
        time = np.arange(-1.0, 2.0, 0.1)
        probability = event_probability(
            time, parameters, np.full(len(COORDS), 0.01), np.ones(len(COORDS))
        )
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))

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

    def test_halo_adds_a_broad_bounded_tail(self):
        base = {
            "epicenter_row": 5.0, "epicenter_col": 6.0,
            "axis_ratio": 1.0, "angle_degrees": 0.0,
            "propagation_law": "ballistic", "apparent_speed_m_per_s": 20.0,
            "front_width_ms": 0.05, "maximum_amplitude": 0.8,
            "prompt_fraction": 0.8, "rise_time_ms": 0.1,
            "peak_time_ms": 0.5, "decay_time_ms": 20.0,
            "initial_lambda_mm": 1.5, "maximum_lambda_mm": 2.0,
            "spread_time_ms": 0.5, "initial_beta": 2.0, "late_beta": 1.5,
            "beta_transition_ms": 5.0, "maximum_distance_mm": 9.0,
            "cutoff_width_mm": 0.3, "baseline_drift_fraction": 0.0,
            "halo_enabled": False,
        }
        time = np.asarray([2.0])
        baseline = np.full(len(COORDS), 0.05)
        core = event_probability(time, base, baseline, np.ones(len(COORDS)))
        with_halo = dict(
            base,
            halo_enabled=True,
            halo_strength=0.3,
            halo_lambda_multiplier=3.0,
            halo_beta=0.8,
            halo_front_width_multiplier=1.5,
        )
        halo = event_probability(time, with_halo, baseline, np.ones(len(COORDS)))
        self.assertTrue(np.all((halo >= 0) & (halo <= 1)))
        farthest = np.argmax(np.linalg.norm(COORDS - np.asarray([5.0, 6.0]), axis=1))
        self.assertGreater(halo[0, farthest], core[0, farthest])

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

    def test_hierarchical_target_and_achieved_peak_labels_agree(self):
        config = load_config(
            Path("simulator_config.json"), Path("profiles/google_main_calibrated.json")
        )
        config["n_events"] = 64
        config["time"] = {"start_ms": -20.0, "end_ms": 10.0, "dt_ms": 0.1}
        _, _, _, truth, _ = simulate(config)
        difference = np.abs(
            truth.target_peak_error_fraction - truth.achieved_peak_error_fraction
        )
        self.assertLess(float(difference.max()), 1e-5)

    def test_diffusive_recovery_uses_diffusion_units(self):
        truth = SimpleNamespace(
            propagation_law="diffusive",
            apparent_speed_m_per_s=np.nan,
            diffusion_coefficient_mm2_per_ms=12.0,
        )
        fields = propagation_recovery_fields(truth, 10.5)
        self.assertTrue(np.isnan(fields["recovered_speed_m_per_s"]))
        self.assertEqual(fields["recovered_diffusion_coefficient_mm2_per_ms"], 10.5)
        self.assertEqual(fields["diffusion_absolute_error_mm2_per_ms"], 1.5)

    def test_shifted_poisson_run_hierarchy_is_supported(self):
        config = json.loads(json.dumps(self.config))
        config["n_events"] = 4
        config["time"] = {"start_ms": -0.1, "end_ms": 0.2, "dt_ms": 0.1}
        config["run_hierarchy"] = {
            "enabled": True,
            "events_per_run_distribution": "shifted_poisson",
            "mean_events_per_run": 3.5,
            "minimum_events_per_run": 1,
            "maximum_events_per_run": 10,
            "baseline_logit_mean": -1.2,
            "baseline_run_logit_sd": 0.2,
            "baseline_event_logit_sd": 0.1,
        }
        result = simulate(config)
        self.assertEqual(len(result[3]), 4)
        self.assertTrue((result[3].run_id >= 0).all())

    def test_spatial_covariance_is_symmetric_positive_semidefinite(self):
        covariance = spatial_covariance(COORDS, 0.4, 1.2)
        np.testing.assert_allclose(covariance, covariance.T)
        self.assertGreater(np.linalg.eigvalsh(covariance).min(), 0)

    def test_quadratic_device_field_is_smooth_centered_and_low_dimensional(self):
        field = quadratic_coordinate_field(COORDS, [0.1, -0.1, 0.05, 0.02, 0.03])
        self.assertEqual(field.shape, (len(COORDS),))
        self.assertAlmostEqual(float(field.mean()), 0.0, places=12)
        with self.assertRaises(ValueError):
            quadratic_coordinate_field(COORDS, [0.1, 0.2])

    def test_global_spatial_mixing_flattens_shape_but_preserves_mean(self):
        parameters = {
            "epicenter_row": 2.0, "epicenter_col": 2.0,
            "axis_ratio": 1.0, "angle_degrees": 0.0,
            "propagation_law": "ballistic", "apparent_speed_m_per_s": 20.0,
            "front_width_ms": 0.05, "maximum_amplitude": 0.5,
            "prompt_fraction": 1.0, "rise_time_ms": 0.1,
            "peak_time_ms": 0.5, "decay_time_ms": 20.0,
            "initial_lambda_mm": 1.0, "maximum_lambda_mm": 1.0,
            "spread_time_ms": 0.5, "initial_beta": 2.0, "late_beta": 2.0,
            "beta_transition_ms": 5.0, "maximum_distance_mm": 9.0,
            "cutoff_width_mm": 0.2, "baseline_drift_fraction": 0.0,
        }
        time = np.asarray([1.0])
        baseline = np.zeros(len(COORDS))
        local = event_probability(time, parameters, baseline, np.ones(len(COORDS)))
        mixed_parameters = dict(parameters, global_spatial_mixing_fraction=0.5)
        mixed = event_probability(time, mixed_parameters, baseline, np.ones(len(COORDS)))
        self.assertAlmostEqual(float(local.mean()), float(mixed.mean()), places=12)
        self.assertLess(float(mixed.std()), float(local.std()))

    def test_low_rank_spatial_field_is_reproducible_centered_and_validated(self):
        config = {
            "enabled": True,
            "modes": [[1.0] + [0.0] * (len(COORDS) - 1)],
            "coefficient_sd": [0.2],
            "maximum_abs_log_sensitivity": 0.75,
        }
        first = sample_low_rank_spatial_field(
            np.random.default_rng(123), config, len(COORDS)
        )
        second = sample_low_rank_spatial_field(
            np.random.default_rng(123), config, len(COORDS)
        )
        np.testing.assert_allclose(first[0], second[0])
        np.testing.assert_allclose(first[1], second[1])
        self.assertAlmostEqual(float(first[0].mean()), 0.0, places=12)
        invalid = dict(config, coefficient_sd=[0.1, 0.2])
        with self.assertRaises(ValueError):
            sample_low_rank_spatial_field(
                np.random.default_rng(123), invalid, len(COORDS)
            )

    def test_device_profile_overrides_generic_config(self):
        config = load_config(Path("simulator_config.json"), Path("profiles/google_fast.json"))
        self.assertEqual(config["profile_name"], "google_fast_phenomenological")
        self.assertEqual(config["strength"]["prompt_fraction"], [0.45, 0.8])

    def test_invalid_config_is_rejected_before_simulation(self):
        config = json.loads(json.dumps(self.config))
        config["time"]["dt_ms"] = 0.0
        with self.assertRaisesRegex(ValueError, "dt_ms"):
            validate_config(config)

        config = json.loads(json.dumps(self.config))
        config["source_model"] = {
            "source_count_choices": [1, 2],
            "source_count_probabilities": [1.0],
        }
        with self.assertRaisesRegex(ValueError, "source_count_probabilities"):
            validate_config(config)

        config = json.loads(json.dumps(self.config))
        config["range"]["initial_lambda_mm"] = [3.0, 2.0]
        with self.assertRaisesRegex(ValueError, "ordered"):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
