import unittest

from ttt import Action, Game, GameConfig, run_game
from ttt.engine import WAIT
from ttt.policies import Policy
from ttt.scoring import outcome, score


def place(game, positions):
    for t, (x, y) in zip(game.tanks, positions):
        t.x, t.y = x, y


class DrawTest(unittest.TestCase):
    def setUp(self):
        self.cfg = GameConfig(num_players=3, draw_max_alive=None, draw_points=1.0)
        self.g = Game(self.cfg, seed=1)
        place(self.g, [(5, 5), (7, 7), (12, 12)])

    def test_unanimous_draw_splits_point(self):
        for pid in (0, 1):
            self.g.apply(pid, Action.offer_draw())
            self.assertFalse(self.g.over)
        self.g.apply(2, Action.offer_draw())
        self.assertTrue(self.g.over)
        self.assertEqual(outcome(self.g), "draw")
        self.assertEqual(score(self.cfg, self.g), [1 / 3] * 3)
        self.assertEqual(self.g.events[-1]["type"], "draw")

    def test_draw_offer_is_free_and_public(self):
        self.g.tanks[0].ap = 0
        self.assertIsNone(self.g.validate(0, Action.offer_draw()))
        self.g.apply(0, Action.offer_draw())
        self.assertEqual(self.g.events[-1]["visible_to"], "all")
        self.assertTrue([t for t in self.g.view(2)["tanks"] if t["id"] == 0][0]["draw_offer"])
        self.assertEqual(self.g.validate(0, Action.offer_draw()), "already offering a draw")
        self.g.apply(0, Action.withdraw_draw())
        self.assertFalse(self.g.tanks[0].draw_offer)

    def test_death_resets_offers(self):
        self.g.apply(0, Action.offer_draw())
        self.g.apply(2, Action.offer_draw())
        self.g.tanks[0].ap = 3
        for _ in range(3):
            self.g.apply(0, Action.shoot(1))
        self.assertFalse(any(t.draw_offer for t in self.g.tanks))
        self.assertFalse(self.g.over)
        self.assertIn("draw_offers_reset", [e["type"] for e in self.g.events])

    def test_default_draw_rules(self):
        cfg = GameConfig()
        self.assertEqual((cfg.draw_points, cfg.draw_max_alive), (0.5, 5))
        g = Game(GameConfig(num_players=4), seed=1)
        place(g, [(1, 1), (5, 5), (9, 9), (13, 13)])
        for pid in range(4):
            g.apply(pid, Action.offer_draw())
        self.assertTrue(g.over)
        self.assertEqual(score(g.cfg, g), [0.125] * 4)  # 0.5 split four ways
        g6 = Game(GameConfig(num_players=6), seed=1)
        self.assertIn("too many tanks", g6.validate(0, Action.offer_draw()))

    def test_draw_cap(self):
        cfg = GameConfig(num_players=3, draw_max_alive=2)
        g = Game(cfg, seed=1)
        self.assertIn("too many tanks", g.validate(0, Action.offer_draw()))

    def test_win_and_timeout_points(self):
        self.g.tanks[0].ap = 6
        place(self.g, [(5, 5), (7, 7), (6, 6)])
        for t in (1, 1, 1, 2, 2, 2):
            self.g.apply(0, Action.shoot(t))
        self.assertEqual(score(self.cfg, self.g), [1.0, 0.0, 0.0])
        g = Game(self.cfg, seed=2)
        self.assertEqual(outcome(g), "timeout")
        self.assertEqual(score(self.cfg, g), [0.0] * 3)


class Sleeper(Policy):
    """Waits (sleeps) every time it is asked; counts how often it was asked."""
    name = "sleeper"

    def reset(self, pid, cfg, seed):
        super().reset(pid, cfg, seed)
        self.asked = []

    def act(self, obs):
        self.asked.append(obs["tick"])
        return WAIT


class Mover(Policy):
    """Moves back and forth once per AP."""
    name = "mover"

    def act(self, obs):
        return Action.move(1 if obs["tick"] % 200 < 100 else -1, 0)


class WaitTest(unittest.TestCase):
    def test_sleepers_wake_on_events_only(self):
        cfg = GameConfig(num_players=2, max_ticks=1000)
        pols = [Sleeper(), Sleeper()]
        res = run_game(cfg, pols, seed=0)
        self.assertEqual(res.outcome, "timeout")
        # asked at tick 1 (starting AP), then only at AP grants (100, 200, ...)
        self.assertEqual(pols[0].asked, [1] + list(range(100, 1001, 100)))

    def test_sleeper_wakes_when_someone_moves(self):
        cfg = GameConfig(num_players=2, max_ticks=300)
        s = Sleeper()
        run_game(cfg, [s, Mover()], seed=3)
        self.assertIn(2, s.asked)  # the mover acted at tick 1; sleeper sees it next tick


class RLFeatureTest(unittest.TestCase):
    def test_mask_and_decode_roundtrip(self):
        from ttt.rl.features import Memory, decode, featurize, legal_mask, PLANES, SCALARS
        from ttt.engine import legal_actions
        cfg = GameConfig(num_players=3)
        g = Game(cfg, seed=1)
        place(g, [(5, 5), (7, 7), (12, 12)])
        g.tanks[0].ap = 3
        obs = g.observation(0)
        planes, scalars = featurize(obs, Memory(0), cfg)
        self.assertEqual(planes.shape, (PLANES, 15, 15))
        self.assertEqual(scalars.shape, (SCALARS,))
        mask = legal_mask(obs, cfg)
        legal = set(legal_actions(obs, cfg))
        for idx in mask.nonzero()[0]:
            a = decode(int(idx), obs, cfg)
            self.assertTrue(a is WAIT or a in legal, (idx, a))
        # 1 wait + 8 moves + upgrade + heart + offer draw + shoot P1 + give P1
        # + invite P1, P2 (into a new team) + announce alliance with P1, P2
        self.assertEqual(int(mask.sum()), 18)

    def test_untrained_agent_plays_a_game(self):
        import torch
        from ttt.rl.agent import RLPolicy
        from ttt.rl.model import PolicyNet
        torch.manual_seed(0)
        m = PolicyNet()
        cfg = GameConfig(max_ticks=3000)
        pols = [RLPolicy(m, record=True) for _ in range(10)]
        res = run_game(cfg, pols, seed=0)
        self.assertAlmostEqual(sum(res.points), {"win": 1.0, "draw": cfg.draw_points, "timeout": 0.0}[res.outcome])
        self.assertTrue(all(p.steps for p in pols))


if __name__ == "__main__":
    unittest.main()
