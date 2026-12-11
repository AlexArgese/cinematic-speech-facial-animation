"""Unit and end-to-end checks for the phase 1 pipeline on synthetic meshes."""
import csv
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline import e0, metrics, naming, regions, sequences, stats

V = sequences.N_FLAME_VERTICES
SUBJECT, CONDITION = "FaceTalk_170731_00024_TA", "FaceTalk_170725_00137_TA"


def moving_mesh(frames, fps, lip_amp, upper_amp, lips, upper, seed=0):
    """Neutral mesh plus sinusoidal motion of known amplitude in two regions."""
    neutral = np.random.default_rng(seed).normal(scale=0.05, size=(V, 3))
    t = np.arange(frames) / fps
    seq = np.repeat(neutral[None], frames, axis=0)
    seq[:, lips, 1] += lip_amp * np.abs(np.sin(2 * np.pi * 2 * t))[:, None]
    seq[:, upper, 1] += upper_amp * np.abs(np.sin(2 * np.pi * 0.5 * t))[:, None]
    return neutral, seq


class NamingTests(unittest.TestCase):
    def test_prediction_and_ground_truth_names(self):
        pred = naming.parse_prediction(f"{SUBJECT}_sentence21_condition_{CONDITION}.npy")
        self.assertEqual((pred.subject, pred.sentence, pred.condition), (SUBJECT, "sentence21", CONDITION))
        self.assertEqual(pred.cluster, f"{SUBJECT}_sentence21")
        self.assertEqual(naming.parse_ground_truth(f"{SUBJECT}_sentence21.npy").condition, None)

    def test_bad_names_raise(self):
        for bad in ["sentence21.npy", f"{SUBJECT}_sentence21_condition_.npy", f"{SUBJECT}_s21.npy"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                naming.parse_prediction(bad)


class AlignmentTests(unittest.TestCase):
    def ramp(self, frames, fps):
        return np.broadcast_to((np.arange(frames) / fps)[:, None, None], (frames, V, 3)).copy()

    def test_sixty_to_thirty_matches_every_second_frame(self):
        pair = sequences.align_pair(self.ramp(278, 60), self.ramp(138, 30), 60, 30)
        self.assertEqual(len(pair.times), 138)
        np.testing.assert_allclose(pair.gt, pair.pred, atol=1e-12)

    def test_gap_of_exactly_two_frames_is_accepted(self):
        # VOCASET sentence25 of FaceTalk_170731_00024_TA: 239 GT frames, 118 predicted.
        pair = sequences.align_pair(self.ramp(239, 60), self.ramp(118, 30), 60, 30)
        self.assertAlmostEqual(pair.duration_gap_s, 2 / 30)
        with self.assertRaisesRegex(ValueError, "Duration mismatch"):
            sequences.align_pair(self.ramp(241, 60), self.ramp(118, 30), 60, 30)

    def test_wrong_rate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duration mismatch"):
            sequences.align_pair(self.ramp(278, 60), self.ramp(138, 30), 30, 30)

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            sequences.align_pair(np.zeros((3, 10, 3)), np.zeros((3, V, 3)), 30, 30)
        with self.assertRaises(ValueError):
            sequences.align_pair(np.zeros((3, V, 3)), np.zeros((3, V, 3)), None, 30)


class MetricTests(unittest.TestCase):
    def test_lve_uses_worst_lip_vertex(self):
        gt = np.zeros((2, V, 3))
        pred = gt.copy()
        pred[:, 10, 0] = 0.003  # 3 mm on one lip vertex
        pred[:, 11, 0] = 0.001
        self.assertAlmostEqual(metrics.lve(gt, pred, [10, 11], squared=False) * 1000, 3.0)
        self.assertAlmostEqual(metrics.lve(gt, pred, [10, 11], squared=True), 9e-6)

    def test_fdd_is_zero_for_identical_and_positive_for_frozen_prediction(self):
        _, gt = moving_mesh(60, 30, 0.002, 0.001, [0, 1], [5, 6])
        reference = gt[0]
        self.assertAlmostEqual(metrics.fdd(gt - reference, gt - reference, [5, 6]), 0.0)
        frozen = np.repeat(gt[:1], len(gt), axis=0)
        self.assertGreater(metrics.fdd(gt - reference, frozen - reference, [5, 6]), 0.0)

    def test_sequence_metrics_recover_known_scaling(self):
        lips, upper = np.arange(0, 40), np.arange(100, 400)
        neutral, gt = moving_mesh(90, 30, 0.004, 0.001, lips, upper)
        pred = neutral + (gt - neutral) * np.where(np.isin(np.arange(V), upper), 0.4, 0.7)[None, :, None]
        out = metrics.sequence_metrics(gt, pred, {"lips": lips, "upper_face": upper}, neutral, neutral)
        self.assertAlmostEqual(out["pred_lips_mm"] / out["gt_lips_mm"], 0.7, places=6)
        self.assertAlmostEqual(out["pred_upper_mm"] / out["gt_upper_mm"], 0.4, places=6)
        self.assertAlmostEqual(out["corr_lips"], 1.0, places=6)
        self.assertAlmostEqual(out["pred_lips_dyn_mm"] / out["gt_lips_dyn_mm"], 0.7, places=6)
        self.assertAlmostEqual(out["pred_upper_dyn_mm"] / out["gt_upper_dyn_mm"], 0.4, places=6)

    def test_dynamic_displacement_ignores_static_offset(self):
        lips, upper = np.arange(0, 40), np.arange(100, 400)
        neutral, gt = moving_mesh(90, 30, 0.004, 0.001, lips, upper)
        shifted = gt + np.array([0.002, 0.0, 0.0])  # constant 2 mm offset
        out = metrics.sequence_metrics(gt, shifted, {"lips": lips, "upper_face": upper}, neutral, neutral)
        self.assertAlmostEqual(out["pred_upper_dyn_mm"], out["gt_upper_dyn_mm"], places=9)
        self.assertGreater(out["pred_upper_mm"], out["gt_upper_mm"])


class RegionTests(unittest.TestCase):
    def test_flame_masks_union_and_exclusion(self):
        masks = {"lips": [1, 2], "forehead": [10, 11], "eye_region": [11, 12, 13],
                 "left_eyeball": [13], "right_eyeball": [14]}
        found = regions.regions_from_flame_masks({k: np.array(v) for k, v in masks.items()})
        np.testing.assert_array_equal(found["upper_face"], [10, 11, 12])
        np.testing.assert_array_equal(found["lips"], [1, 2])

    def test_missing_mask_lists_available_keys(self):
        with self.assertRaisesRegex(KeyError, "available"):
            regions.regions_from_flame_masks({"lips": np.array([1])})

    def test_validation_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            regions.validate_regions({"lips": np.array([0, V])}, V)

    def test_flame_masks_pickle_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "FLAME_masks.pkl"
            with open(path, "wb") as handle:
                pickle.dump({"lips": np.array([3, 4])}, handle)
            np.testing.assert_array_equal(regions.load_flame_masks(path)["lips"], [3, 4])


class BootstrapTests(unittest.TestCase):
    def test_constant_values_give_degenerate_interval(self):
        rows = {"x": np.ones(12)}
        interval = stats.cluster_bootstrap(rows, np.repeat(np.arange(4), 3), stats.mean_of("x"), 200)
        self.assertEqual((interval.estimate, interval.low, interval.high, interval.n_clusters), (1, 1, 1, 4))

    def test_single_cluster_has_no_interval(self):
        interval = stats.cluster_bootstrap({"x": np.arange(5.0)}, ["a"] * 5, stats.mean_of("x"))
        self.assertTrue(np.isnan(interval.low))

    def test_percent_change_is_ratio_of_sums(self):
        rows = {"p": np.array([1.0, 3.0]), "g": np.array([2.0, 6.0])}
        self.assertAlmostEqual(stats.percent_change("p", "g")(rows), -50.0)


class EndToEndTests(unittest.TestCase):
    def test_cli_on_synthetic_vocaset_layout(self):
        lips_box_neutral = None
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "gt").mkdir()
            (tmp / "pred").mkdir()
            lips, upper = np.arange(0, 50), np.arange(200, 600)
            # One subject: every sentence shares the subject's template, as in VOCASET.
            for frames, sentence in zip([241, 211, 181], ["sentence21", "sentence22", "sentence23"]):
                neutral, gt = moving_mesh(frames, 60, 0.004, 0.001, lips, upper)
                lips_box_neutral = neutral
                np.save(tmp / "gt" / f"{SUBJECT}_{sentence}.npy", gt.reshape(len(gt), -1))
                pred = neutral + (gt[::2] - neutral) * np.where(np.isin(np.arange(V), upper), 0.5, 0.8)[None, :, None]
                np.save(tmp / "pred" / f"{SUBJECT}_{sentence}_condition_{CONDITION}.npy", pred.astype(np.float32))
            np.save(tmp / "pred" / f"{SUBJECT}_sentence99_condition_{CONDITION}.npy", pred.astype(np.float32))
            masks = {"lips": lips, "forehead": upper[:200], "eye_region": upper[200:],
                     "left_eyeball": np.array([4000]), "right_eyeball": np.array([4001])}
            with open(tmp / "masks.pkl", "wb") as handle:
                pickle.dump(masks, handle)
            with open(tmp / "templates.pkl", "wb") as handle:
                pickle.dump({SUBJECT: lips_box_neutral}, handle)
            e0.main(["--gt-dir", str(tmp / "gt"), "--pred", f"synthetic={tmp / 'pred'}",
                     "--regions", f"flame:{tmp / 'masks.pkl'}", "--templates", str(tmp / "templates.pkl"),
                     "--out", str(tmp / "out"), "--n-boot", "200"])
            with open(tmp / "out" / "summary.csv") as handle:
                summary = next(csv.DictReader(handle))
            with open(tmp / "out" / "skipped.csv") as handle:
                skipped = list(csv.DictReader(handle))
            self.assertEqual(int(summary["predictions"]), 3)
            self.assertAlmostEqual(float(summary["lips_change_pct"]), -20.0, places=4)
            self.assertAlmostEqual(float(summary["upper_change_pct"]), -50.0, places=4)
            self.assertAlmostEqual(float(summary["upper_minus_lips_pp"]), -30.0, places=4)
            self.assertAlmostEqual(float(summary["lips_dyn_change_pct"]), -20.0, places=4)
            self.assertAlmostEqual(float(summary["upper_dyn_change_pct"]), -50.0, places=4)
            self.assertEqual(len(skipped), 1)
            self.assertIn("missing ground truth", skipped[0]["reason"])
            self.assertTrue((tmp / "out" / "summary.md").exists())
            self.assertTrue((tmp / "out" / "run_info.json").exists())


if __name__ == "__main__":
    unittest.main()
