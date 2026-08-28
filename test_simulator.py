#!/usr/bin/env python3
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analyze_fast import COORDS
from simulate_events import (
    drifting_baseline_probability,
    elliptical_distance,
    event_probability,
    load_config,
    qp_dephasing_rate_per_us,
    qp_relaxation_coefficient_per_us,
    quadratic_coordinate_field,
    sample_low_rank_spatial_field,
    sample_event_schedule,
    sample_parameters,
    simulate,
    solve_qp_dynamics,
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

    def test_event_onset_shifts_response_and_control_removes_radiation(self):
        parameters = self._base_parameters()
        parameters["event_onset_ms"] = 1.0
        time = np.asarray([0.0, 0.9, 1.0, 2.0])
        baseline = np.full(len(COORDS), 0.1)
        shifted = event_probability(time, parameters, baseline, np.ones(len(COORDS)))
        np.testing.assert_allclose(
            shifted[:2], np.broadcast_to(baseline, shifted[:2].shape)
        )
        self.assertGreater(float(shifted[-1].mean()), 0.1)
        control = event_probability(
            time,
            dict(parameters, is_control=True),
            baseline,
            np.ones(len(COORDS)),
        )
        np.testing.assert_allclose(control, np.broadcast_to(baseline, control.shape))

    def test_event_schedule_is_reproducible_and_has_exact_control_count(self):
        config = json.loads(json.dumps(self.config))
        config["event_timing"] = {
            "onset_time_ms": [0.25, 0.75],
            "control_fraction": 0.1,
        }
        first = sample_event_schedule(config, 32, 123)
        second = sample_event_schedule(config, 32, 123)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertTrue(np.all((first[0] >= 0.25) & (first[0] <= 0.75)))
        self.assertEqual(int(first[1].sum()), 3)

    def test_qp_relaxation_coefficient_has_expected_physical_scale(self):
        coefficient = qp_relaxation_coefficient_per_us(191.0, 5.0)
        self.assertGreater(coefficient, 4.0e4)
        self.assertLess(coefficient, 4.5e4)

    def test_qp_solver_is_stable_and_matches_pure_trapping_solution(self):
        time_ms = np.asarray([-0.1, 0.0, 0.1, 0.2])
        generation = np.zeros((len(time_ms), 2))
        generation[1:] = 1e-6
        density = solve_qp_dynamics(
            time_ms,
            generation,
            trapping_rate_per_us=0.05,
            recombination_rate_per_us=0.0,
        )
        equilibrium = 1e-6 / 0.05
        expected_at_100_us = equilibrium * (1 - np.exp(-0.05 * 100.0))
        np.testing.assert_allclose(density[2], expected_at_100_us, rtol=1e-12)
        self.assertTrue(np.all(density >= 0))
        self.assertTrue(np.all(density[1:] <= equilibrium))

    def test_qp_backend_produces_bounded_targeted_response_and_diagnostics(self):
        parameters = self._base_parameters()
        parameters.update(
            {
                "temporal_backend": "qp_ode",
                "target_peak_error_fraction": 0.55,
                "qp_trapping_rate_per_us": 0.05,
                "qp_recombination_rate_per_us": 100.0,
                "qp_generation_scale_per_us": 2e-7,
                "qp_baseline_t1_us": 30.0,
                "qp_measurement_exposure_us": 1.0,
                "qp_al_gap_uev": 191.0,
                "qp_qubit_frequency_ghz": 5.0,
                "qp_maximum_radiation_probability": 0.999,
            }
        )
        time = np.arange(-0.2, 6.0, 0.1)
        baseline = np.full(len(COORDS), 0.1)
        probability, diagnostics = event_probability(
            time,
            parameters,
            baseline,
            np.ones(len(COORDS)),
            return_diagnostics=True,
        )
        early = (time >= 0) & (time < 5.0)
        self.assertAlmostEqual(
            float(probability[early].mean(axis=1).max()), 0.55, places=5
        )
        np.testing.assert_allclose(
            probability[time < 0],
            np.broadcast_to(baseline, probability[time < 0].shape),
        )
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))
        self.assertGreater(float(np.max(diagnostics["x_qp"])), 0.0)
        self.assertLess(float(np.min(diagnostics["t1_us"])), 30.0)
        self.assertEqual(diagnostics["x_qp"].shape, probability.shape)

    def test_separated_qp_source_lifetime_controls_drive_decay(self):
        parameters = self._base_parameters()
        parameters.update(
            {
                "temporal_backend": "qp_ode",
                "qp_source_decay_mode": "independent_lognormal",
                "qp_source_lifetime_ms": 6.0,
                "qp_trapping_rate_per_us": 0.05,
                "qp_recombination_rate_per_us": 100.0,
                "qp_generation_scale_per_us": 2e-7,
                "qp_baseline_t1_us": 30.0,
                "qp_measurement_exposure_us": 1.0,
                "qp_al_gap_uev": 191.0,
                "qp_qubit_frequency_ghz": 5.0,
                "qp_maximum_radiation_probability": 0.999,
            }
        )
        time = np.arange(-0.2, 30.0, 0.1)
        baseline = np.full(len(COORDS), 0.1)
        first = event_probability(time, parameters, baseline, np.ones(len(COORDS)))
        changed_legacy_decay = dict(parameters, decay_time_ms=80.0)
        second = event_probability(
            time, changed_legacy_decay, baseline, np.ones(len(COORDS))
        )
        np.testing.assert_allclose(first, second)
        longer_source = dict(parameters, qp_source_lifetime_ms=24.0)
        third = event_probability(time, longer_source, baseline, np.ones(len(COORDS)))
        self.assertGreater(float(third[time > 20].mean()), float(first[time > 20].mean()))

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
        self.assertEqual(len(first), 5)
        self.assertEqual(len(first[3]), 2)

    def test_saved_probability_includes_matching_time_dependent_baseline(self):
        config = json.loads(json.dumps(self.config))
        config["n_events"] = 2
        config["time"] = {"start_ms": -0.1, "end_ms": 0.2, "dt_ms": 0.1}
        config["output"]["save_probabilities"] = True
        (
            _,
            probabilities,
            time_ms,
            truth,
            baselines,
            baseline_probabilities,
        ) = simulate(config, include_baseline_probabilities=True)
        self.assertEqual(baseline_probabilities.shape, probabilities.shape)
        for event in range(config["n_events"]):
            expected = drifting_baseline_probability(
                time_ms,
                baselines[event],
                truth.iloc[event].baseline_drift_fraction,
            ).astype(np.float16)
            np.testing.assert_array_equal(baseline_probabilities[event], expected)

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

    def test_profile_inheritance_composes_qp_backend_with_google_profile(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5_qp_ode.json"),
        )
        self.assertEqual(config["profile_name"], "google_general_spatial_v5_qp_ode")
        self.assertEqual(config["temporal_model"]["backend"], "qp_ode")
        self.assertEqual(config["propagation"]["ballistic_speed_m_per_s"], [10.0, 35.0])
        self.assertNotIn("base_profile", config)

    def test_separated_qp_profile_samples_bounded_independent_source_lifetime(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5_qp_ode_separated.json"),
        )
        parameters = sample_parameters(
            np.random.default_rng(1),
            config,
            physics_rng=np.random.default_rng(2),
            source_rng=np.random.default_rng(3),
        )
        self.assertEqual(parameters["qp_source_decay_mode"], "independent_lognormal")
        self.assertGreaterEqual(parameters["qp_source_lifetime_ms"], 2.0)
        self.assertLessEqual(parameters["qp_source_lifetime_ms"], 100.0)

    def test_simulation_can_return_saved_qp_physics_arrays(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5_qp_ode.json"),
        )
        config["n_events"] = 2
        config["time"] = {"start_ms": -0.1, "end_ms": 0.4, "dt_ms": 0.1}
        result = simulate(
            config,
            include_baseline_probabilities=True,
            include_physics_arrays=True,
        )
        self.assertEqual(len(result), 7)
        physics = result[-1]
        expected_shape = (2, 5, len(COORDS))
        for name in (
            "qp_generation_rate_per_us",
            "x_qp",
            "delta_gamma1_per_us",
            "t1_us",
            "radiation_probability",
        ):
            self.assertEqual(physics[name].shape, expected_shape)
            self.assertTrue(np.isfinite(physics[name]).all())
        self.assertTrue((result[3].temporal_backend == "qp_ode").all())

    def test_simulation_accepts_an_arbitrary_qec_layout(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/generic_qec_qp_ode.json"),
        )
        config["n_events"] = 2
        config["time"] = {"start_ms": -0.01, "end_ms": 0.03, "dt_ms": 0.01}
        config["event_timing"] = {"onset_time_ms": 0.0, "control_fraction": 0.0}
        custom_coords = np.asarray(
            [[-1.5, -0.5], [0.0, 0.0], [1.5, 0.5], [0.0, 2.0]], dtype=float
        )
        result = simulate(
            config,
            coords=custom_coords,
            include_physics_arrays=True,
        )
        self.assertEqual(result[0].shape, (2, 4, 4))
        self.assertEqual(result[-1]["t1_us"].shape, (2, 4, 4))
        self.assertTrue(
            result[3]["epicenter_row"].between(
                custom_coords[:, 0].min() - 2.0,
                custom_coords[:, 0].max() + 2.0,
            ).all()
        )

    def test_generic_qec_profile_emits_a_true_no_radiation_control(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/generic_qec_qp_ode.json"),
        )
        config["n_events"] = 10
        config["time"] = {"start_ms": 0.0, "end_ms": 1.0, "dt_ms": 0.01}
        result = simulate(config, include_physics_arrays=True)
        truth = result[3]
        controls = truth["is_control"].to_numpy(dtype=bool)
        self.assertEqual(int(controls.sum()), 1)
        physics = result[-1]
        np.testing.assert_array_equal(physics["radiation_probability"][controls], 0)
        baseline_t1 = np.asarray(
            [
                [float(value) for value in row.split(";")]
                for row in truth.loc[controls, "qp_baseline_t1_by_qubit_us"]
            ]
        )
        expected = np.broadcast_to(
            baseline_t1[:, None, :], physics["t1_us"][controls].shape
        )
        np.testing.assert_allclose(physics["t1_us"][controls], expected)

    def test_fixed_device_hardware_preserves_qubit_calibration_pattern(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/generic_qec_qp_ode.json"),
        )
        config["n_events"] = 3
        config["time"] = {"start_ms": 0.0, "end_ms": 0.02, "dt_ms": 0.01}
        config["event_timing"] = {"onset_time_ms": 0.01, "control_fraction": 1.0}
        truth = simulate(config, include_physics_arrays=True)[3]
        maps = np.asarray(
            [
                [float(value) for value in row.split(";")]
                for row in truth["qp_baseline_t1_by_qubit_us"]
            ]
        )
        normalized = maps / maps.mean(axis=1, keepdims=True)
        np.testing.assert_allclose(
            normalized,
            np.broadcast_to(normalized[0], normalized.shape),
            rtol=2e-7,
        )
        np.testing.assert_allclose(maps, np.broadcast_to(maps[0], maps.shape))
        for column in (
            "qp_baseline_t2_by_qubit_us",
            "qp_qubit_frequency_by_qubit_ghz",
        ):
            values = np.asarray(
                [
                    [float(value) for value in row.split(";")]
                    for row in truth[column]
                ]
            )
            np.testing.assert_allclose(
                values, np.broadcast_to(values[0], values.shape)
            )
        self.assertEqual(truth["qp_device_id"].nunique(), 1)

    def test_qp_dephasing_and_frequency_shift_are_optional_physics_outputs(self):
        rate = qp_dephasing_rate_per_us(np.asarray([0.0, 1e-5, 1e-4]), 0.4)
        self.assertEqual(rate[0], 0.0)
        self.assertTrue(np.all(np.diff(rate) > 0))
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/generic_qec_qp_ode_phase_experimental.json"),
        )
        config["n_events"] = 1
        config["time"] = {"start_ms": 0.0, "end_ms": 0.05, "dt_ms": 0.01}
        config["event_timing"] = {"onset_time_ms": 0.01, "control_fraction": 0.0}
        physics = simulate(config, include_physics_arrays=True)[-1]
        self.assertGreater(float(physics["delta_gamma_phi_per_us"].max()), 0.0)
        self.assertLess(float(physics["frequency_shift_ghz"].min()), 0.0)
        self.assertTrue(np.all(physics["t2_us"] <= 2 * physics["t1_us"] * (1 + 1e-6)))

    def test_long_recovery_profile_covers_50ms_with_one_control(self):
        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/generic_qec_qp_ode_long_recovery_50ms.json"),
        )
        validate_config(config)
        self.assertGreater(config["time"]["end_ms"], 50.0)
        self.assertLessEqual(config["time"]["dt_ms"], 0.005)
        onsets, controls = sample_event_schedule(
            config, config["n_events"], config["seed"]
        )
        self.assertEqual(int(controls.sum()), 1)
        self.assertTrue(np.all((onsets >= 0.1) & (onsets <= 0.3)))

        config["n_events"] = 1
        config["event_timing"]["control_fraction"] = 0.0
        result = simulate(config, include_physics_arrays=True)
        truth = result[3]
        physics = result[-1]
        baseline_t1 = np.asarray(
            [
                float(value)
                for value in truth["qp_baseline_t1_by_qubit_us"].iloc[0].split(";")
            ]
        )
        baseline_rate = 1.0 / baseline_t1
        excess_rate = np.maximum(
            1.0 / physics["t1_us"][0] - baseline_rate,
            0.0,
        ).mean(axis=1)
        self.assertLess(float(excess_rate[-1] / excess_rate.max()), 0.2)

    def test_qp_parameters_use_an_independent_rng_stream(self):
        empirical = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5.json"),
        )
        qp = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5_qp_ode.json"),
        )
        separated_qp = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5_qp_ode_separated.json"),
        )
        for config in (empirical, qp, separated_qp):
            config["n_events"] = 4
            config["time"] = {"start_ms": -0.1, "end_ms": 0.3, "dt_ms": 0.1}
        empirical_result = simulate(empirical)
        qp_result = simulate(qp)
        separated_result = simulate(separated_qp)
        np.testing.assert_allclose(empirical_result[4], qp_result[4])
        np.testing.assert_allclose(empirical_result[4], separated_result[4])
        shared_truth = [
            "epicenter_row",
            "epicenter_col",
            "maximum_amplitude",
            "baseline_total_errors",
            "decay_time_ms",
        ]
        np.testing.assert_allclose(
            empirical_result[3][shared_truth], qp_result[3][shared_truth]
        )
        np.testing.assert_allclose(
            empirical_result[3][shared_truth], separated_result[3][shared_truth]
        )
        shared_qp_truth = [
            "qp_trapping_rate_per_us",
            "qp_recombination_rate_per_us",
            "qp_generation_scale_per_us",
            "qp_baseline_t1_us",
            "qp_measurement_exposure_us",
        ]
        np.testing.assert_allclose(
            qp_result[3][shared_qp_truth], separated_result[3][shared_qp_truth]
        )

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

        config = json.loads(json.dumps(self.config))
        config["temporal_model"] = {
            "backend": "qp_ode",
            "qp_ode": {"trapping_rate_per_us": 0.05},
        }
        with self.assertRaisesRegex(ValueError, "generation_scale_per_us"):
            validate_config(config)

        config = load_config(
            Path("simulator_config.json"),
            Path("profiles/google_general_spatial_v5_qp_ode.json"),
        )
        config["temporal_model"]["qp_ode"]["source_decay_mode"] = "unknown"
        with self.assertRaisesRegex(ValueError, "source_decay_mode"):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
