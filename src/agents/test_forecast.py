"""Focused checks for latest complete forecast hour selection."""
import unittest

import pandas as pd

from src.agents.forecast import latest_complete_hour


class LatestCompleteHourTest(unittest.TestCase):
    def test_uses_previous_complete_hour(self):
        idx = pd.date_range("2026-12-25", periods=3, freq="h", tz="UTC")
        df = pd.DataFrame({"temp_c": [10.0, 11.0, None]}, index=idx)
        self.assertEqual(latest_complete_hour(df), idx[1])

    def test_rejects_when_no_complete_hour_exists(self):
        idx = pd.date_range("2026-12-25", periods=2, freq="h", tz="UTC")
        df = pd.DataFrame({"temp_c": [None, None]}, index=idx)
        with self.assertRaisesRegex(ValueError, "no feature row"):
            latest_complete_hour(df)


if __name__ == "__main__":
    unittest.main()
