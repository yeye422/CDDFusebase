import unittest

import numpy as np

from e2_drpr_evaluation import (
    CONTROLS, E2, FIELDS, PREVIOUS_RUNNER_SHA256, TARGETS, assess_candidate,
    ms_screen_comparison, same_scoring_sources,
)


class DRPRScreenTest(unittest.TestCase):
    scenes = ["10", "20", "30", "40"]
    candidate = "DRPR-G100"

    def screen(self, candidate_ms_ssim):
        arms = (*CONTROLS, self.candidate)
        values = {key: {arm: np.full(4, .5) for arm in arms} for key in FIELDS}
        for key, target in TARGETS.items():
            values[key][self.candidate] += target + .01
        values["MS_SSIM"][E2] = np.asarray([.5, .5, .5, np.nan])
        for arm in CONTROLS:
            if arm != E2:
                values["MS_SSIM"][arm] = np.asarray([.5, np.nan, .5, .5])
        # An unrelated arm excludes scene 30 from the omnibus table only.
        values["MS_SSIM"]["E2-G20"][2] = np.nan
        values["MS_SSIM"][self.candidate] = np.asarray(candidate_ms_ssim)
        common = {key: np.isfinite(list(group.values())).all(axis=0) for key, group in values.items()}
        return assess_candidate(self.candidate, values, common, self.scenes)

    def test_reference_missing_scene_does_not_block_matched_or_historical_screen(self):
        result = self.screen([.6, np.nan, .6, np.nan])
        self.assertTrue(result["mode_a_passed"])
        self.assertTrue(result["mode_b_passed"])
        matched = result["matched_ms_ssim_coverage"]
        self.assertEqual(matched["fixed_e2_count"], 3)
        self.assertEqual(matched["reference_nonfinite_ids"], ["20"])
        self.assertEqual(matched["candidate_newly_nonfinite_ids"], [])
        self.assertEqual(matched["common_ids"], ["10", "30"])
        self.assertEqual(matched["stats"]["count"], 2)

    def test_newly_nonfinite_candidate_scene_blocks_screen_against_that_reference(self):
        result = self.screen([np.nan, np.nan, .9, .9])
        self.assertFalse(result["mode_a_passed"])
        self.assertFalse(result["mode_b_passed"])
        self.assertNotIn("MS_SSIM", result["structure_gains"])
        self.assertEqual(result["matched_ms_ssim_coverage"]["candidate_newly_nonfinite_ids"], ["10"])

    def test_no_common_scenes_make_comparison_ineligible(self):
        values = {E2: np.asarray([.5]), "ref": np.asarray([np.nan]), "new": np.asarray([.8])}
        result = ms_screen_comparison(values, ["10"], "ref", "new")
        self.assertFalse(result["eligible"])
        self.assertEqual(result["stats"]["count"], 0)

    def test_raw_scores_reused_only_for_known_runner_and_matching_dependencies(self):
        current = {"e2_drpr_evaluation.py": "current", "utils/Evaluator.py": "metric"}
        legacy = {**current, "e2_drpr_evaluation.py": PREVIOUS_RUNNER_SHA256}
        self.assertTrue(same_scoring_sources(current, current))
        self.assertTrue(same_scoring_sources(legacy, current))
        self.assertFalse(same_scoring_sources({**legacy, "utils/Evaluator.py": "different"}, current))
        self.assertFalse(same_scoring_sources({**legacy, "e2_drpr_evaluation.py": "unknown"}, current))


if __name__ == "__main__":
    unittest.main()
