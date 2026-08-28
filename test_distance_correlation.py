#!/usr/bin/env python3
import unittest

import numpy as np
import pandas as pd

from analyze_distance_correlation import (
    binary_connected_correlation,
    curve_value,
    fit_curve,
)


class DistanceCorrelationTests(unittest.TestCase):
    def test_binary_connected_correlation_detects_matching_qubits(self):
        samples = np.asarray(
            [[0, 0, 1], [1, 1, 0], [0, 0, 0], [1, 1, 1]], dtype=float
        )
        covariance, correlation = binary_connected_correlation(samples)
        self.assertGreater(covariance[0, 1], 0)
        self.assertAlmostEqual(correlation[0, 1], 1.0)

    def test_gaussian_curve_fit_recovers_synthetic_shape(self):
        distance = np.asarray([1.0, 1.4, 2.0, 2.8, 4.0, 5.5])
        expected = np.asarray([0.02, 0.20, 1.8])
        observed = curve_value("gaussian", distance, expected)
        curve = pd.DataFrame(
            {
                "distance_mean_mm": distance,
                "pearson_correlation": observed,
                "pair_count": np.full(len(distance), 10),
            }
        )
        fitted = fit_curve("gaussian", curve)
        self.assertAlmostEqual(fitted["offset"], expected[0], places=4)
        self.assertAlmostEqual(fitted["amplitude"], expected[1], places=4)
        self.assertAlmostEqual(fitted["correlation_length_mm"], expected[2], places=4)


if __name__ == "__main__":
    unittest.main()
