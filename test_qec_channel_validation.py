#!/usr/bin/env python3
import unittest

import numpy as np

from qec_channel_validation import (
    I2,
    STATE_VECTORS,
    _apply_single_qubit_kraus,
    compare_models,
    exact_gad_dephasing_kraus,
    ptgad_kraus,
    simulate_parity_memory,
)


class QecChannelValidationTests(unittest.TestCase):
    def test_kraus_sets_are_trace_preserving(self):
        for kraus in (
            exact_gad_dephasing_kraus(20.0, 30.0, 1.0, 0.01),
            ptgad_kraus(20.0, 30.0, 1.0),
        ):
            completeness = sum(
                (operator.conj().T @ operator for operator in kraus),
                np.zeros((2, 2), dtype=np.complex128),
            )
            np.testing.assert_allclose(completeness, I2, atol=2e-7)

    def test_exact_zero_temperature_relaxation_has_expected_population(self):
        duration = 1.5
        t1 = 12.0
        excited = STATE_VECTORS["1"]
        rho = np.outer(excited, excited.conj())
        result = _apply_single_qubit_kraus(
            rho, exact_gad_dephasing_kraus(t1, 2 * t1, duration, 0.0)
        )
        self.assertAlmostEqual(float(result[1, 1].real), np.exp(-duration / t1))
        self.assertAlmostEqual(float(result[0, 0].real), 1 - np.exp(-duration / t1))

    def test_exact_channel_has_requested_t2_coherence(self):
        duration = 0.8
        t1 = 20.0
        t2 = 15.0
        plus = STATE_VECTORS["+"]
        rho = np.outer(plus, plus.conj())
        result = _apply_single_qubit_kraus(
            rho, exact_gad_dephasing_kraus(t1, t2, duration, 0.0)
        )
        self.assertAlmostEqual(
            float(result[0, 1].real), 0.5 * np.exp(-duration / t2)
        )

    def test_detector_distribution_is_normalized(self):
        result = simulate_parity_memory(
            "exact_gad",
            "z_memory_11",
            t1_us=20.0,
            t2_us=20.0,
            rounds=3,
            cycle_duration_us=1.0,
            equilibrium_excited_population=0.01,
        )
        self.assertAlmostEqual(sum(result["distribution"].values()), 1.0)
        self.assertEqual(result["detector_probability"].shape, (3,))

    def test_ptgad_difference_grows_for_a_stronger_burst(self):
        weak = compare_models(
            "z_memory_00",
            t1_us=100.0,
            t2_us=200.0,
            rounds=3,
            cycle_duration_us=1.0,
            equilibrium_excited_population=0.0,
        )
        strong = compare_models(
            "z_memory_00",
            t1_us=5.0,
            t2_us=10.0,
            rounds=3,
            cycle_duration_us=1.0,
            equilibrium_excited_population=0.0,
        )
        self.assertGreater(
            strong["detector_distribution_tv"], weak["detector_distribution_tv"]
        )
        self.assertGreater(strong["data_memory_error_abs_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
