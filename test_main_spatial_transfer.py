import unittest

import numpy as np

from evaluate_fast_spatial_on_main import (
    cluster_bootstrap_coverage_interval,
    mapped_main_observations,
    spatial_features,
)


class MainSpatialTransferTests(unittest.TestCase):
    def test_main_channel_exclusion_is_explicit_and_configurable(self):
        observations = np.arange(2 * 3 * 27).reshape(2, 3, 27)
        mapped = mapped_main_observations(observations, excluded_channel=5)
        self.assertEqual(mapped.shape, (2, 3, 26))
        np.testing.assert_array_equal(mapped[:, :, :5], observations[:, :, :5])
        np.testing.assert_array_equal(mapped[:, :, 5:], observations[:, :, 6:])
        with self.assertRaises(ValueError):
            mapped_main_observations(observations, excluded_channel=27)

    def test_cluster_bootstrap_interval_is_reproducible(self):
        outside = np.asarray([False, True, False, False, True])
        datasets = np.asarray([0, 0, 1, 2, 2])
        first = cluster_bootstrap_coverage_interval(
            outside, datasets, seed=9, replicates=200
        )
        second = cluster_bootstrap_coverage_interval(
            outside, datasets, seed=9, replicates=200
        )
        np.testing.assert_allclose(first, second)
        self.assertTrue(0 <= first[0] <= first[1] <= 1)

    def test_features_are_finite_and_amplitude_normalized(self):
        rng = np.random.default_rng(7)
        time_ms = np.arange(-20.0, 10.0, 0.1)
        observations = rng.binomial(1, 0.1, size=(2, len(time_ms), 26)).astype(np.uint8)
        event = (time_ms >= 0) & (time_ms < 2)
        observations[:, event, :5] = 1
        features = spatial_features(observations, time_ms)
        self.assertEqual(features["map_shape"].shape, (2, 5 * 26))
        self.assertEqual(features["pairwise_structure"].shape, (2, 5 * 6))
        self.assertTrue(np.isfinite(features["map_shape"]).all())
        sums = features["map_shape"].reshape(2, 5, 26).sum(axis=2)
        self.assertTrue(np.all((np.isclose(sums, 1.0)) | (np.isclose(sums, 0.0))))


if __name__ == "__main__":
    unittest.main()
