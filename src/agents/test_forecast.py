"""Focused checks for latest complete forecast hour selection."""
import unittest

import pandas as pd

from src.agents.forecast import latest_complete_hour, latest_issue_hour
from src.models.zoo import L, SEQ_COLS


class LatestCompleteHourTest(unittest.TestCase):
    def test_uses_previous_complete_hour(self):
        idx = pd.date_range("2026-12-25", periods=L + 2, freq="h", tz="UTC")
        data = {c: [10.0] * len(idx) for c in SEQ_COLS}
        data["temp_c"] = [10.0] * len(idx)
        df = pd.DataFrame(data, index=idx)
        df.loc[idx[-1], "temp_c"] = None
        self.assertEqual(latest_complete_hour(df), idx[-2])

    def test_rejects_when_no_complete_hour_exists(self):
        idx = pd.date_range("2026-12-25", periods=2, freq="h", tz="UTC")
        df = pd.DataFrame({c: [None, None] for c in SEQ_COLS}, index=idx)
        df["temp_c"] = [None, None]
        with self.assertRaisesRegex(ValueError, "no feature row"):
            latest_complete_hour(df)

    def test_uses_hour_with_complete_sequence_history(self):
        idx = pd.date_range("2026-12-25", periods=L + 2, freq="h", tz="UTC")
        data = {c: [1.0] * len(idx) for c in SEQ_COLS}
        data["temp_c"] = [1.0] * len(idx)
        df = pd.DataFrame(data, index=idx)
        df.loc[idx[-2], "temp_c"] = None
        self.assertEqual(latest_complete_hour(df), idx[-3])

    def test_latest_issue_uses_complete_feature_hour(self):
        idx = pd.date_range("2026-12-25", periods=L + 2, freq="h", tz="UTC")
        data = {c: [1.0] * len(idx) for c in SEQ_COLS}
        data["temp_c"] = [1.0] * len(idx)
        df = pd.DataFrame(data, index=idx)
        df.loc[idx[-1], "temp_c"] = None
        self.assertEqual(latest_issue_hour(df), idx[-2])


if __name__ == "__main__":
    unittest.main()
