import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan_strict_windows import fragment_l2


class StrictWindowPlanTests(unittest.TestCase):
    def test_longest_l2_has_three_contiguous_parts_below_cap(self):
        start, end = 57 + 1 / 30, 212 + 13 / 30
        windows = fragment_l2({"start_s": start, "end_s": end}, 241 + 5 / 30, cap_seconds=60)
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0]["core_start_s"], start)
        self.assertEqual(windows[-1]["core_end_s"], end)
        for i, w in enumerate(windows):
            self.assertAlmostEqual(w["end_s"] - w["start_s"], 59.8)
            self.assertAlmostEqual(w["core_start_s"] * 30, round(w["core_start_s"] * 30))
            if i:
                self.assertEqual(windows[i - 1]["core_end_s"], w["core_start_s"])

    def test_exactly_sixty_seconds_is_split(self):
        windows = fragment_l2({"start_s": 10, "end_s": 62}, 100, cap_seconds=60)
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(w["end_s"] - w["start_s"] < 60 for w in windows))

    def test_episode_edges_clip_padding(self):
        windows = fragment_l2({"start_s": 0, "end_s": 59}, 59)
        self.assertEqual(len(windows), 1)
        self.assertEqual((windows[0]["start_s"], windows[0]["end_s"]), (0, 59))

    def test_eighty_second_default_preserves_previously_over_sixty_l2(self):
        windows = fragment_l2({"start_s": 10, "end_s": 80}, 100)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["end_s"] - windows[0]["start_s"], 78)

    def test_exactly_eighty_seconds_is_split(self):
        windows = fragment_l2({"start_s": 10, "end_s": 82}, 100)
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(w["end_s"] - w["start_s"] < 80 for w in windows))

    def test_longest_l2_still_needs_three_parts_under_eighty(self):
        windows = fragment_l2({"start_s": 57 + 1 / 30, "end_s": 212 + 13 / 30}, 241 + 5 / 30)
        self.assertEqual(len(windows), 3)


if __name__ == "__main__":
    unittest.main()
