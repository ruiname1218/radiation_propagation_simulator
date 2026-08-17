import unittest

import numpy as np

from evaluate_fast_spatial_on_main import spatial_features


class MainSpatialTransferTests(unittest.TestCase):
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
