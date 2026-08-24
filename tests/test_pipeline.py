import importlib.util
from pathlib import Path
import unittest

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "forescan_pipeline.py"
spec = importlib.util.spec_from_file_location("forescan_pipeline", MODULE_PATH)
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)


class PipelineTests(unittest.TestCase):
    def test_threshold_trigger_respects_cooldown(self):
        risk = np.array([0.1, 0.9, 0.8, 0.95, 0.1])
        t_idx = np.array([0, 100, 200, 300, 400])
        out = fp.simulate_triggers_threshold(risk, t_idx, sfreq=100.0, thr=0.5, cooldown_s=2.0)
        np.testing.assert_array_equal(out, np.array([100, 300]))

    def test_early_recall_and_lead_time(self):
        triggers = np.array([700])
        episodes = [(10.0, 1.0)]
        recall, median_lead, leads = fp.early_recall_and_lead_to_onset(
            triggers, episodes, sfreq=100.0, horizon_s=2.5, early_window_s=2.0
        )
        self.assertEqual(recall, 1.0)
        self.assertAlmostEqual(median_lead, 3.0)
        self.assertEqual(leads, [3.0])

    def test_window_shapes_match(self):
        pupil = np.linspace(-1, 1, 1000).astype(np.float32)
        feat, t_feat = fp.window_features(pupil, sfreq=100.0, win_s=2.0, step_s=1.0)
        seq, t_seq = fp.window_sequences(pupil, sfreq=100.0, win_s=2.0, step_s=1.0)
        self.assertEqual(feat.shape[0], seq.shape[0])
        np.testing.assert_array_equal(t_feat, t_seq)
        self.assertEqual(feat.shape[1], 5)


if __name__ == "__main__":
    unittest.main()
