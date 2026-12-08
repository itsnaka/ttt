import json
import os
import tempfile
import unittest

from ttt import Action, Game, GameConfig, legal_actions, make_policy, run_game
from ttt.policies import Policy
from ttt.replay import Replay


def place(game, positions):
    for t, (x, y) in zip(game.tanks, positions):
        t.x, t.y = x, y


def types(events):
    return [e["type"] for e in events]


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.cfg = GameConfig(num_players=3)
        self.g = Game(self.cfg, seed=1)
        place(self.g, [(5, 5), (7, 7), (10, 10)])

    def test_setup(self):
        g = Game(GameConfig(), seed=3)
        self.assertEqual(len(g.tanks), 10)
        self.assertEqual(len({(t.x, t.y) for t in g.tanks}), 10)
        for t in g.tanks:
            self.assertEqual((t.hearts, t.ap, t.range), (3, 1, 2))
            self.assertTrue(0 <= t.x < 15 and 0 <= t.y < 15)

    def test_no_ap_no_actions(self):
        self.g.tanks[0].ap = 0
        # only free actions: draw offer, invites, public announcements
        self.assertEqual(set(legal_actions(self.g.view(0), self.cfg)), {
            Action.offer_draw(), Action.invite(1), Action.invite(2), Action.announce(1), Action.announce(2)})
        self.assertIn("not enough AP", self.g.validate(0, Action.move(1, 0)))

    def test_move(self):
        self.g.apply(0, Action.move(1, 1))
        self.assertEqual((self.g.tanks[0].x, self.g.tanks[0].y, self.g.tanks[0].ap), (6, 6, 0))

    def test_move_blocked_and_off_board(self):
        place(self.g, [(6, 7), (7, 7), (0, 0)])
        self.assertEqual(self.g.validate(0, Action.move(1, 0)), "square occupied")
        self.assertEqual(self.g.validate(2, Action.move(-1, 0)), "off board")

    def test_shoot_range(self):
        self.g.tanks[0].ap = 2
        self.assertIsNone(self.g.validate(0, Action.shoot(1)))                 # dist 2
        self.assertEqual(self.g.validate(0, Action.shoot(2)), "out of range")  # dist 5
        self.g.apply(0, Action.shoot(1))
        self.assertEqual(self.g.tanks[1].hearts, 2)

    def test_kill_removes_tank_and_ap_is_lost(self):
        self.g.tanks[0].ap = 3
        self.g.tanks[1].ap = 4
        for _ in range(3):
            self.g.apply(0, Action.shoot(1))
        self.assertFalse(self.g.tanks[1].alive)
        self.assertEqual(self.g.tanks[0].ap, 0)      # no loot
        self.assertEqual(self.g.tanks[1].ap, 0)      # AP lost
        self.assertEqual(self.g.validate(0, Action.shoot(1)), "no such living tank")
        # removed from play: no longer blocks its square, not in anyone's view
        self.assertNotIn(1, [t["id"] for t in self.g.view(2)["tanks"]])
        self.g.tanks[0].ap = 1
        place(self.g, [(6, 7)])
        self.assertIsNone(self.g.validate(0, Action.move(1, 0)))

    def test_upgrade_and_heart(self):
        self.g.tanks[0].ap = 6
        self.g.apply(0, Action.upgrade_range())
        self.g.apply(0, Action.add_heart())
        t = self.g.tanks[0]
        self.assertEqual((t.range, t.hearts, t.ap), (3, 4, 0))
        self.assertIn("not enough AP", self.g.validate(0, Action.upgrade_range()))

    def test_give_ap(self):
        self.g.tanks[0].ap = 3
        self.g.tanks[1].ap = 0
        self.assertEqual(self.g.validate(0, Action.give_ap(2, 1)), "out of range")
        self.g.apply(0, Action.give_ap(1, 2))
        self.assertEqual((self.g.tanks[0].ap, self.g.tanks[1].ap), (1, 2))
        self.assertIn("not enough AP", self.g.validate(0, Action.give_ap(1, 2)))


class InformationTest(unittest.TestCase):
    """Others' AP, hearts, range and actions are hidden; positions and kills are public."""

    def setUp(self):
        self.g = Game(GameConfig(num_players=3), seed=1)
        place(self.g, [(5, 5), (7, 7), (10, 10)])
        for t in self.g.tanks:
            self.g.observation(t.id)  # drain the cursor

    def test_view_shows_only_positions_of_others(self):
        v = self.g.view(0)
        self.assertEqual(set(v["self"]), {"id", "x", "y", "hearts", "ap", "range", "alive", "draw_offer", "team_left", "draw_left"})
        for t in v["tanks"]:
            self.assertEqual(set(t), {"id", "x", "y", "draw_offer"})

    def test_who_sees_what(self):
        self.g.tanks[0].ap = 10
        self.g.apply(0, Action.move(1, 0))          # public
        self.g.apply(0, Action.upgrade_range())      # private
        self.g.apply(0, Action.give_ap(1, 1))        # giver + recipient
        for _ in range(3):
            self.g.apply(0, Action.shoot(1))         # shooter; victim feels hits; kill public
        o0 = types(self.g.observation(0)["new_events"])
        o1 = types(self.g.observation(1)["new_events"])
        o2 = types(self.g.observation(2)["new_events"])
        self.assertEqual(o0, ["move", "upgrade_range", "give_ap", "shoot", "shoot", "shoot", "death"])
        self.assertEqual(o1, ["move", "received_ap", "hit", "hit", "hit", "death"])
        self.assertEqual(o2, ["move", "death"])
        hit = next(e for e in self.g.events if e["type"] == "hit")
        self.assertNotIn("by", hit)
        self.assertEqual(self.g.view(2)["kills"], [{"tick": 0, "victim": 1, "killer": 0}])
        # observation only returns events since the last one
        self.assertEqual(self.g.observation(2)["new_events"], [])


class Greedy(Policy):
    """Always tries to act whenever it has AP."""
    name = "greedy"

    def act(self, obs):
        legal = legal_actions(obs, self.cfg)
        return legal[0] if legal else None


class RunnerTest(unittest.TestCase):
    def test_one_action_per_tick_and_ap_schedule(self):
        cfg = GameConfig(max_ticks=1000)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.jsonl")
            run_game(cfg, [Greedy() for _ in range(10)], seed=5, log_path=path)
            with open(path) as f:
                recs = [json.loads(l) for l in f]
        actions = {"move", "shoot", "give_ap", "upgrade_range", "add_heart"}
        for r in recs:
            if r["type"] != "tick":
                continue
            self.assertLessEqual(sum(e["type"] in actions for e in r["events"]), 1, r)
            for e in r["events"]:
                self.assertIn("visible_to", e)
                if e["type"] == "ap_grant":
                    self.assertEqual(r["tick"] % 100, 0)
        # everyone starts with 1 AP and wants to act at tick 1 -> contention
        t1 = next(r for r in recs if r["type"] == "tick" and r["tick"] == 1)
        c = next(e for e in t1["events"] if e["type"] == "contention")
        self.assertEqual(c["visible_to"], [])
        self.assertEqual(sum(e["type"] == "dropped" for e in t1["events"]), 9)

    def test_deterministic(self):
        cfg = GameConfig()
        names = ["aggressive"] * 4 + ["sniper"] * 3 + ["random"] * 3
        a = run_game(cfg, [make_policy(n) for n in names], seed=11)
        b = run_game(cfg, [make_policy(n) for n in names], seed=11)
        self.assertEqual((a.winner, a.ticks, a.placements), (b.winner, b.ticks, b.placements))

    def test_game_finishes_and_replays(self):
        cfg = GameConfig()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.jsonl")
            res = run_game(cfg, [make_policy("aggressive") for _ in range(10)], seed=2, log_path=path)
            self.assertIsNotNone(res.winner)
            r = Replay(path)
            final = r.state_at(res.ticks)
            self.assertEqual([t["id"] for t in final["tanks"] if t["alive"]], [res.winner])
            self.assertIn("Tick", r.render(res.ticks // 2))


if __name__ == "__main__":
    unittest.main()
