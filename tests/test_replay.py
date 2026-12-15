import unittest
from unittest.mock import patch

from evaluation.replay import CASES, replay


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_matrix(self):
        self.assertEqual(len(CASES), 16)
        for name, (action, _) in CASES.items():
            with self.subTest(name=name):
                clean, bad, down = [await replay(name, mode)
                                    for mode in ("reviewed", "invented", "offline")]
                self.assertEqual(clean["action"], action)
                self.assertEqual(bad["text"], down["text"])
                self.assertNotIn("definitely caused", bad["text"])
                if clean["outcome"] == "report_no_model":
                    self.assertEqual(clean["text"], down["text"])
                else:
                    self.assertEqual(bad["outcome"], "rejected_502")
                    self.assertEqual(down["outcome"], "rejected_503")
                    self.assertEqual(clean["text"].split("\n\n")[0], bad["text"])

    async def test_report_never_calls_adapter(self):
        with patch("evaluation.replay.generate_explanation") as adapter:
            row = await replay("repeated_improvement", "offline")
            adapter.assert_not_called()
            self.assertEqual(row["outcome"], "report_no_model")

    async def test_missing_zero_and_positive_are_distinct(self):
        actions = [(await replay(name))["action"]
                   for name in ("missing_reading", "zero_loss", "recorded_loss")]
        self.assertEqual(actions, [
            "collect_performance_readings", "capture_affected_period", "compare_data_centers",
        ])
