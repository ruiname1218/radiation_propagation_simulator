#!/usr/bin/env python3
import unittest
from pathlib import Path

import numpy as np

from extract_main_event_windows import decode_errors
from extract_main_totals import RECORD_BYTES


class RealEventBankTests(unittest.TestCase):
    def test_main_fixed_width_decoder(self):
        expected = []
        records = []
        for row in range(10):
            measured = np.asarray([(row + qubit) % 2 for qubit in range(27)], dtype=np.uint8)
            expected.append(1 - measured)
            values = [row, row * 100, *measured.tolist(), int(measured.sum())]
            fields = [f"{value:.18e} " for value in values]
            fields[-1] = fields[-1][:-1] + "\n"
            record = "".join(fields).encode("ascii")
            self.assertEqual(len(record), RECORD_BYTES)
            records.append(record)
        block = b"".join(records)
        errors = decode_errors(block)
        self.assertEqual(errors.shape, (10, 27))
        self.assertEqual(errors.dtype, np.uint8)
        self.assertTrue(np.isin(errors, [0, 1]).all())
        np.testing.assert_array_equal(errors, np.asarray(expected))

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
