import csv
import json
import os
import shutil
import tempfile
import unittest

from ttt.config import GameConfig
from ttt.policies import make_policy
from ttt.progress import build_page, read_baseline, read_metrics, read_samples
from ttt.runner import run_game


class ProgressPageTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.run = os.path.join(self.root, "r1")
        os.makedirs(self.run)
        rows = [{"iter": 1, "train_points": 0.08, "games": 4, "draws": 2, "eval_vs_mix": ""},
                {"iter": 2, "train_points": 0.09, "games": 4, "draws": 3, "eval_vs_mix": 0.12}]
        with open(os.path.join(self.run, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(self.root, "r1.out"), "w") as f:
            f.write("sniper/0.5 baseline: {'vs_mix': 0.221, 'vs_loyal': 0.206} (chance = 0.100)\n")
        pols = [make_policy("sniper/0.5") for _ in range(10)]
        run_game(GameConfig(max_ticks=3000), pols, seed=3, log_path=os.path.join(self.run, "sample_iter0002.jsonl"))

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_reads_metrics_baseline_and_samples(self):
        rows = read_metrics(self.run)
        self.assertEqual([r["iter"] for r in rows], [1.0, 2.0])
        self.assertIsNone(rows[0]["eval_vs_mix"])
        self.assertEqual(read_baseline(self.run)["vs_mix"], 0.221)
        with open(os.path.join(self.run, "baseline.json"), "w") as f:
            json.dump({"vs_mix": 0.3}, f)
        self.assertEqual(read_baseline(self.run)["vs_mix"], 0.3)  # the file wins over the log
        s = read_samples(self.run)
        self.assertEqual(len(s), 1)
        self.assertTrue(os.path.exists(os.path.join(self.run, s[0]["href"])))

    def test_page_embeds_data(self):
        html = build_page(self.run, refresh=60)
        self.assertIn('http-equiv="refresh" content="60"', html)
        self.assertIn('"run": "r1"', html)
        self.assertNotIn("__DATA__", html)


if __name__ == "__main__":
    unittest.main()
