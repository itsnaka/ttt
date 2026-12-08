import os
import random
import tempfile
import unittest
from collections import Counter

import torch

from ttt.rl.model import PolicyNet, save
from ttt.rl.train import LOYAL_TENTHS, TrainConfig, league_from_disk, training_lineup, trim_league


class TablesTest(unittest.TestCase):
    def test_table_mix(self):
        rng = random.Random(0)
        tc = TrainConfig(selfplay_frac=0.15, loyal_frac=0.35)
        kinds = Counter()
        for _ in range(4000):
            kind, seats = training_lineup(rng, tc, [10, 20], 10)
            kinds[kind] += 1
            self.assertEqual(len(seats), 10)
            learners = sum(k == "learner" for k, _ in seats)
            if kind == "selfplay":
                self.assertEqual(learners, 10)
            elif kind == "loyal":
                self.assertIn(learners, (1, 2))
                for k, bot in seats:
                    if k != "learner":
                        self.assertEqual(k, "scripted")   # no snapshots at a loyal table
                        self.assertIn(round(float(bot.split("/")[1]) * 10), LOYAL_TENTHS)
            else:
                self.assertIn(learners, (1, 2, 3))
        self.assertAlmostEqual(kinds["selfplay"] / 4000, 0.15, delta=0.03)
        self.assertAlmostEqual(kinds["loyal"] / 4000, 0.35, delta=0.03)

    def test_league_keeps_newest_and_a_spread(self):
        snaps = {}
        for it in range(10, 1010, 10):
            snaps[it] = it
            trim_league(snaps, 12)
        keys = sorted(snaps)
        self.assertEqual(len(keys), 12)
        self.assertEqual(keys[-6:], list(range(950, 1010, 10)))   # newest half kept
        old = keys[:6]
        self.assertLess(old[0], 200)                                # every era still represented
        self.assertLess(max(b - a for a, b in zip(old, old[1:] + [950])), 300)

    def test_league_from_disk(self):
        m = PolicyNet(hidden=8, blocks=1, memory=8)
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            for it in range(10, 310, 10):
                save(m, os.path.join(old, "iter_%04d.pt" % it), iter=it)
            for it in (260, 270):
                save(m, os.path.join(new, "iter_%04d.pt" % it), iter=it)
            snaps = league_from_disk([(new, 270), (old, 250)], 6)
            keys = sorted(snaps)
            self.assertEqual(len(keys), 6)
            self.assertEqual(keys[0], 10)
            self.assertEqual(keys[-1], 270)
            self.assertNotIn(280, keys)   # the old run past the starting point is left out
            self.assertTrue(all(isinstance(next(iter(v.values())), torch.Tensor) for v in snaps.values()))


if __name__ == "__main__":
    unittest.main()
