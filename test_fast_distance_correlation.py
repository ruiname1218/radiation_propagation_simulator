import unittest

import numpy as np
import pandas as pd

from analyze_fast_distance_correlation import equal_event_mean_curve, slice_window


class FastDistanceCorrelationTests(unittest.TestCase):
    def test_equal_event_mean_averages_correlations_without_pooling(self):
        base = pd.DataFrame(
            {
                "distance_bin": [0, 1],
                "distance_low_mm": [0.0, 1.1],
                "distance_high_mm": [1.1, 1.6],
                "distance_mean_mm": [1.0, np.sqrt(2.0)],
                "pair_count": [35, 34],
                "sample_count": [100, 100],
                "connected_covariance": [0.01, 0.02],
                "pearson_correlation": [0.1, 0.2],
                "pair_correlation_sd": [0.0, 0.0],
            }
        )
        second = base.copy()
        second["pearson_correlation"] = [0.3, -0.2]
        second["connected_covariance"] = [0.03, -0.02]
        result = equal_event_mean_curve([base, second])
        np.testing.assert_allclose(result.pearson_correlation, [0.2, 0.0])
        np.testing.assert_allclose(result.connected_covariance, [0.02, 0.0])
        self.assertEqual(result.sample_count.iloc[0], 200)

    def test_slice_window_uses_fast_three_microsecond_grid(self):
        event = np.arange(4000 * 2).reshape(4000, 2)
        selected = slice_window(event, 0.3, 1.0)
        self.assertEqual(len(selected), 233)
        np.testing.assert_array_equal(selected[0], event[100])


if __name__ == "__main__":
    unittest.main()
