#!/usr/bin/env python3
import unittest
from pathlib import Path

import numpy as np

from extract_main_event_windows import decode_errors
from extract_main_totals import RECORD_BYTES


class RealEventBankTests(unittest.TestCase):
    def test_main_fixed_width_decoder(self):
        path = Path("extracted/MAIN_DATASETS/MAIN_DATASET_0.csv")
        with path.open("rb") as stream:
            block = stream.read(10 * RECORD_BYTES)
        errors = decode_errors(block)
        self.assertEqual(errors.shape, (10, 27))
        self.assertEqual(errors.dtype, np.uint8)
        self.assertTrue(np.isin(errors, [0, 1]).all())

    def test_extracted_event_bank_schema(self):
        path = Path("real_event_bank/main_strong_events.npz")
        if not path.exists():
            self.skipTest("event bank has not been extracted")
        archive = np.load(path)
        self.assertEqual(archive["observations"].shape, (315, 1200, 27))
        self.assertEqual(archive["time_ms"][0], -20.0)
        self.assertAlmostEqual(archive["time_ms"][-1], 99.9)


if __name__ == "__main__":
    unittest.main()
