import unittest

import numpy as np

from ttt import Action, Game, GameConfig, run_game
from ttt.engine import WAIT
from ttt.policies import Policy, make_policy


def place(game, positions):
    for t, (x, y) in zip(game.tanks, positions):
        t.x, t.y = x, y


def types(events):
    return [e["type"] for e in events]


def drain(g):
    for t in g.tanks:
        g.observation(t.id)


def kill(g, shooter, victim):
    g.tanks[shooter].ap += g.tanks[victim].hearts
    g.tanks[shooter].range = 20
    while g.tanks[victim].alive:
        g.apply(shooter, Action.shoot(victim))


def pact(g, a, b, team=None):
    """a invites b (into `team`, or a new team); b accepts. Returns the team id."""
    g.apply(a, Action.invite(b, team))
    inv = max(i for i, v in g.invites.items() if v["to"] == b)
    g.apply(b, Action.accept(inv))
    return g.priority[b][-1]


class TeamTest(unittest.TestCase):
    def setUp(self):
        self.cfg = GameConfig(num_players=4, team_actions_per_day=50, draw_actions_per_day=50)
        self.g = Game(self.cfg, seed=1)
        place(self.g, [(0, 0), (14, 14), (7, 7), (0, 14)])
        drain(self.g)

    def test_invite_any_distance_and_private(self):
        self.g.apply(0, Action.invite(1))  # (0,0) -> (14,14): distance doesn't matter
        o1, o2 = self.g.observation(1), self.g.observation(2)
        self.assertEqual(types(o1["new_events"]), ["invite"])
        self.assertEqual(o1["invites"][0]["from"], 0)
        self.assertEqual(o2["new_events"], [])  # third parties see nothing
        self.assertEqual(self.g.validate(0, Action.invite(1)), "already invited")

    def test_accept_forms_team_and_first_team_is_main(self):
        t = pact(self.g, 0, 1)
        self.assertEqual(self.g.teams[t], [0, 1])
        self.assertEqual(self.g.priority[0], [t])
        self.assertEqual(self.g.priority[1], [t])
        self.assertEqual(self.g.view(1)["teams"], [{"id": t, "members": [0, 1], "rank": 1}])
        self.assertEqual(self.g.view(2)["teams"], [])
        self.assertNotIn("join", types(self.g.observation(2)["new_events"]))

    def test_multiple_teams_priority_and_set_main(self):
        a = pact(self.g, 0, 1)
        b = pact(self.g, 2, 1)
        self.assertEqual(self.g.priority[1], [a, b])  # new teams join at the bottom
        self.assertEqual(self.g.view(1)["teams"][1]["rank"], 2)
        drain(self.g)
        self.g.apply(1, Action.set_main(b))
        self.assertEqual(self.g.priority[1], [b, a])
        self.assertEqual(types(self.g.observation(1)["new_events"]), ["set_main"])
        self.assertEqual(self.g.observation(0)["new_events"], [])  # teammates don't learn your ranking
        self.assertEqual(self.g.validate(1, Action.set_main(b)), "already your main team")

    def test_invite_into_existing_team_shows_roster(self):
        t = pact(self.g, 0, 1)
        drain(self.g)
        self.g.apply(1, Action.invite(2, t))
        inv = self.g.observation(2)["new_events"][0]
        self.assertEqual(inv["members"], [0, 1])
        self.g.apply(2, Action.accept(inv["invite"]))
        self.assertEqual(self.g.teams[t], [0, 1, 2])
        for p in (0, 1, 2):  # every member learns of the new member
            self.assertIn("join", types(self.g.observation(p)["new_events"]))
        self.assertNotIn("join", types(self.g.observation(3)["new_events"]))

    def test_leave(self):
        t = pact(self.g, 0, 1)
        self.g.apply(1, Action.leave(t))
        self.assertEqual(self.g.teams[t], [0])
        self.assertEqual(self.g.priority[1], [])
        self.g.apply(0, Action.leave(t))
        self.assertNotIn(t, self.g.teams)

    def test_announcements_public_and_can_lie(self):
        self.g.apply(0, Action.announce(3))  # not actually teamed with 3
        self.assertEqual(self.g.events[-1]["visible_to"], "all")
        self.assertEqual(self.g.view(2)["claims"][0], [3])
        self.g.apply(0, Action.denounce(3))
        self.assertEqual(self.g.view(2)["claims"][0], [])
        self.assertIsNotNone(self.g.validate(0, Action.denounce(3)))

    def test_betrayal_is_hidden_and_allowed(self):
        pact(self.g, 0, 2)
        place(self.g, [(6, 6), (14, 14), (7, 7), (0, 14)])
        self.g.tanks[0].ap = 1
        self.assertIsNone(self.g.validate(0, Action.shoot(2)))  # teams are not binding
        self.g.apply(0, Action.shoot(2))
        bet = [e for e in self.g.events if e["type"] == "betrayal"]
        self.assertEqual(len(bet), 1)
        self.assertEqual(bet[0]["visible_to"], [])  # god view only
        self.assertTrue([e for e in self.g.events if e["type"] == "shoot"][-1]["teammate"])

    def test_daily_budgets(self):
        cfg = GameConfig(num_players=3, team_actions_per_day=2, draw_actions_per_day=1)
        g = Game(cfg, seed=0)
        g.tanks[0].ap = 0
        g.apply(0, Action.announce(1))
        g.apply(0, Action.invite(1))
        self.assertIn("no team actions left", g.validate(0, Action.invite(2)))
        self.assertIsNone(g.validate(0, Action.offer_draw()))  # separate budget
        g.apply(0, Action.offer_draw())
        self.assertIn("no draw actions left", g.validate(0, Action.withdraw_draw()))
        g.grant_ap()
        self.assertIsNone(g.validate(0, Action.invite(2)))
        self.assertIsNone(g.validate(0, Action.withdraw_draw()))

    def test_death_cancels_invites_but_keeps_membership(self):
        t = pact(self.g, 0, 1)
        self.g.apply(0, Action.invite(2, t))
        kill(self.g, 3, 0)
        self.assertEqual(self.g.invites, {})
        self.assertEqual(self.g.teams[t], [0, 1])


class JuryTest(unittest.TestCase):
    def setUp(self):
        self.cfg = GameConfig(num_players=6, jury_threshold=2, team_actions_per_day=50, draw_actions_per_day=50)
        self.g = Game(self.cfg, seed=2)
        place(self.g, [(0, 0), (2, 0), (4, 0), (6, 0), (8, 0), (10, 0)])

    def test_one_vote_awards_ap_and_is_secret(self):
        kill(self.g, 5, 0)
        kill(self.g, 5, 1)
        drain(self.g)
        self.assertIsNotNone(self.g.vote_reason(2, 3))  # the living can't vote
        self.g.cast_vote(0, 3)
        self.g.cast_vote(1, 3)
        self.assertEqual(self.g.vote_reason(0, 4), "already voted today")
        ap = self.g.tanks[3].ap
        self.assertEqual(self.g.close_jury(), [3])
        self.assertEqual(self.g.tanks[3].ap, ap + 1)
        self.assertEqual(types(self.g.observation(3)["new_events"]), ["jury_award"])
        self.assertEqual(self.g.observation(4)["new_events"], [])
        self.assertIn("jury_vote", types(self.g.observation(0)["new_events"]))
        self.assertEqual(self.g.view(1)["jury"]["votes"], {})  # reset after the round

    def juror(self, pid, book):
        kill(self.g, 5 if pid != 5 else 4, pid)
        self.g.set_friendliness(pid, book)
        p = Policy()
        p.reset(pid, self.cfg, 0)
        return p

    def test_vote_backs_a_friend_next_to_enemies(self):
        # P2 and P4 are both friends of P0; P4 sits next to P5, whom P0 hates (P5 killed it).
        place(self.g, [(0, 0), (2, 0), (0, 10), (6, 0), (10, 2), (10, 0)])
        p = self.juror(0, {2: 9, 4: 9, 1: 5, 3: 5})
        self.assertEqual(self.g.friendliness[0][5], 0.0)
        self.assertEqual(p.vote(self.g.view(0)), 4)

    def test_vote_abstains_without_friends(self):
        p = self.juror(0, {1: 1, 2: 1, 3: 1, 4: 1})
        self.assertIsNone(p.vote(self.g.view(0)))

    def test_vote_avoids_wasting_on_tank_already_over_threshold(self):
        place(self.g, [(0, 0), (2, 0), (0, 14), (14, 14), (8, 0), (10, 0)])
        p = self.juror(0, {2: 8, 3: 8, 1: 5, 4: 5})
        kill(self.g, 5, 1)
        self.g.cast_vote(1, 2)
        kill(self.g, 5, 4)
        self.g.cast_vote(4, 2)    # P2 already has the 2 it needs
        self.assertEqual(p.vote(self.g.view(0)), 3)


class FriendlinessTest(unittest.TestCase):
    def test_books_are_private_and_policy_owned(self):
        g = Game(GameConfig(num_players=3), seed=0)
        g.set_friendliness(0, {1: 9.5, 2: -4})
        self.assertEqual(g.view(0)["friendliness"], {1: 9.5, 2: 0.0})  # clipped to 0..10
        self.assertEqual(g.view(1)["friendliness"], {0: 5.0, 2: 5.0})   # only your own book

    def test_killer_pinned_at_zero(self):
        g = Game(GameConfig(num_players=3), seed=0)
        g.set_friendliness(1, {0: 10})
        kill(g, 0, 1)
        self.assertEqual(g.friendliness[1][0], 0.0)
        g.set_friendliness(1, {0: 10, 2: 7})   # the victim's policy can't undo it
        self.assertEqual(g.friendliness[1], {0: 0.0, 2: 7.0})
        self.assertEqual(g.friendliness[0][1], 5.0)  # the killer's own book is its business

    def test_runner_syncs_books(self):
        from ttt.run import DEFAULT_POLICIES
        names = DEFAULT_POLICIES.split(",")
        res = run_game(GameConfig(max_ticks=20000), [make_policy(n) for n in names], seed=3)
        moved = [v for a, row in enumerate(res.friendliness) for v in row if v is not None and v != 5.0]
        self.assertTrue(moved)
        for k in [x for x in res.interactions if x[3] == "kill"]:
            self.assertEqual(res.friendliness[k[2]][k[1]], 0.0)

    def test_scripted_book_reacts_to_gifts_and_suspicion(self):
        cfg = GameConfig(num_players=3)
        g = Game(cfg, seed=0)
        place(g, [(5, 5), (6, 6), (14, 14)])
        bot = make_policy("sniper/0.5")
        bot.reset(0, cfg, 0)
        drain(g)
        g.tanks[1].ap = 3
        g.apply(1, Action.give_ap(0, 1))
        bot.remember(g.observation(0))
        self.assertGreater(bot.friendliness[1], 5.0)
        g.tanks[2].range = 20
        g.tanks[2].ap = 1
        g.apply(2, Action.shoot(0))      # shooter unknown to P0; only P1 is close enough to suspect
        before = dict(bot.friendliness)
        bot.remember(g.observation(0))
        self.assertLess(bot.friendliness[1], before[1])
        self.assertEqual(bot.friendliness[2], before[2])


class Diplomat(Policy):
    """Accepts any invite even with 0 AP; otherwise sleeps."""
    name = "diplomat"

    def act(self, obs):
        if obs["invites"]:
            return Action.accept(obs["invites"][0]["id"])
        return WAIT


class Inviter(Policy):
    name = "inviter"

    def act(self, obs):
        a = Action.invite(1)
        return a if self.ok(obs, a) and not obs["teams"] else WAIT


class InviteAndShoot(Policy):
    """On its first turn: invites P1 (team action) and shoots P1 (tick action)."""
    name = "invite_and_shoot"

    def act(self, obs):
        if not obs["sent"] and not obs["teams"] and obs["self"]["team_left"] > 0:
            return Action.invite(1)
        if obs["self"]["ap"] >= 1 and self.ok(obs, Action.shoot(1)):
            return Action.shoot(1)
        return WAIT


class Mover(Policy):
    name = "mover"

    def act(self, obs):
        if obs["self"]["ap"] < 1:
            return WAIT
        return Action.move(0, 1) if self.ok(obs, Action.move(0, 1)) else Action.move(0, -1)


class RunnerTest(unittest.TestCase):
    def test_team_action_does_not_use_the_tick(self):
        cfg = GameConfig(num_players=2, max_ticks=1, starting_ap=1)
        g_cfg = cfg
        res = run_game(g_cfg, [InviteAndShoot(), Mover()], seed=5, log_path=None)
        self.assertEqual(res.stats["team_actions"], 1)
        self.assertEqual(res.stats["actions"], 1)  # one tick action still happened on tick 1
        self.assertEqual(res.stats["decisions"], 3)  # P0 asked twice (after its invite), P1 once


    def test_zero_ap_player_can_still_accept(self):
        cfg = GameConfig(num_players=2, max_ticks=500, starting_ap=0)
        res = run_game(cfg, [Inviter(), Diplomat()], seed=0)
        self.assertEqual(res.stats["joins"], 1)
        self.assertEqual(res.priority[0], res.priority[1])

    def test_bots_with_teams_play_quickly(self):
        from ttt.run import DEFAULT_POLICIES
        lineup = DEFAULT_POLICIES.split(",")
        for seed in range(5):
            res = run_game(GameConfig(max_ticks=20000), [make_policy(n) for n in lineup], seed=seed)
            self.assertIn(res.outcome, ("win", "draw"))
            self.assertLess(res.stats["decisions"], 40000)


class RLTeamTest(unittest.TestCase):
    def test_mask_decode_with_teams(self):
        from ttt.rl.features import HEADS, N_GLOBAL, decode, legal_mask
        cfg = GameConfig(num_players=3, team_actions_per_day=50, draw_actions_per_day=50)
        g = Game(cfg, seed=1)
        place(g, [(5, 5), (7, 7), (12, 12)])
        t = pact(g, 1, 0)
        g.apply(2, Action.invite(0))
        g.apply(0, Action.announce(1))
        obs = g.observation(0)
        mask = legal_mask(obs, cfg)
        nn_ = 15 * 15
        idx = lambda h, x, y: N_GLOBAL + HEADS.index(h) * nn_ + y * 15 + x
        self.assertTrue(mask[idx("accept", 12, 12)])
        self.assertEqual(decode(idx("accept", 12, 12), obs, cfg).type.value, "accept")
        self.assertTrue(mask[idx("leave", 7, 7)])
        self.assertEqual(decode(idx("leave", 7, 7), obs, cfg), Action.leave(t))
        self.assertTrue(mask[idx("invite_main", 12, 12)])
        self.assertEqual(decode(idx("invite_main", 12, 12), obs, cfg), Action.invite(2, t))
        self.assertTrue(mask[idx("invite_new", 12, 12)])  # a side pact, separate from my main team
        self.assertEqual(decode(idx("invite_new", 12, 12), obs, cfg), Action.invite(2, None))
        self.assertFalse(mask[idx("announce", 7, 7)])     # already announced
        self.assertTrue(mask[idx("denounce", 7, 7)])
        self.assertFalse(mask[idx("set_main", 7, 7)])     # already main
        for i in mask.nonzero()[0]:
            a = decode(int(i), obs, cfg)
            self.assertTrue(a is WAIT or g.validate(0, a) is None, (i, a))

    def test_ppo_update_on_sequences(self):
        import torch
        from ttt.rl.agent import RLPolicy
        from ttt.rl.model import PolicyNet
        from ttt.rl.train import TrainConfig, friend_targets, ppo_update
        torch.manual_seed(0)
        m = PolicyNet(hidden=8, blocks=1, memory=16)
        cfg = GameConfig(num_players=4, max_ticks=600)
        pols = [RLPolicy(m, record=True) for _ in range(4)]
        res = run_game(cfg, pols, seed=0)
        trajs = []
        for i, p in enumerate(pols):
            st = p.steps
            trajs.append({k: np.stack([s[k] for s in st]) if k in ("planes", "scalars", "mask", "h")
                          else np.array([s[k] for s in st], dtype=np.int64 if k == "action" else np.float32)
                          for k in ("planes", "scalars", "mask", "h", "action", "logp", "value")})
            trajs[-1]["reward"] = res.points[i] + 0.3
            trajs[-1]["mask"] = np.packbits(trajs[-1]["mask"], axis=1)  # as train.py stores it
            trajs[-1].update(friend_targets(np.array([s["tick"] for s in st]), np.stack([s["cells"] for s in st]),
                                            i, res.interactions, 225))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        out = ppo_update(m, opt, trajs, TrainConfig(seq_len=8, minibatch=64, epochs=1), torch.device("cpu"))
        self.assertEqual(out["steps"], sum(len(p.steps) for p in pols))
        self.assertTrue(np.isfinite(out["pg_loss"]))
        # first epoch, first minibatch: the policy hasn't moved yet, so recomputed log-probs match
        self.assertLess(abs(out["approx_kl"]), 0.05)

    def test_friend_targets(self):
        from ttt.rl.train import friend_targets
        ticks = np.array([1, 50, 150])
        cells = np.array([[-1, 10, 20], [-1, 10, 20], [-1, 10, -1]], dtype=np.int16)
        inter = [(40, 1, 0, "gift", 2), (100, 2, 0, "hit", 1), (120, 2, 0, "kill", 1)]
        out = friend_targets(ticks, cells, 0, inter, 225)
        f = out["ftgt"].astype(np.float32)
        self.assertGreater(f[0, 10], 0.8)            # P1 is about to give me 2 AP
        self.assertAlmostEqual(f[1, 10], 0.5, 3)     # ... already given: nothing more to come
        self.assertEqual(f[0, 20], 0.0)              # P2 will kill me
        self.assertFalse(out["fmask"][2, 20])        # P2 not on the board at that decision

    def test_team_share(self):
        from ttt.rl.train import team_share
        from ttt.runner import GameResult
        r = GameResult(seed=0, outcome="draw", winner=None, survivors=[0, 1], points=[0.5, 0.5, 0, 0],
                       ticks=1, placements=[], teams={"0": [0, 1, 2], "1": [2, 3]}, priority=[[0], [0], [1, 0], []])
        self.assertAlmostEqual(team_share(r, 0), 0.25)  # mates 1 (0.5) and 2 (0)
        self.assertAlmostEqual(team_share(r, 2), 0.0)   # main team is {2, 3}
        self.assertEqual(team_share(r, 3), 0.0)         # no team


if __name__ == "__main__":
    unittest.main()


class RangeCapTest(unittest.TestCase):
    def test_range_capped_at_4(self):
        g = Game(GameConfig(num_players=2), seed=0)
        g.tanks[0].ap = 9
        g.apply(0, Action.upgrade_range())
        g.apply(0, Action.upgrade_range())
        self.assertEqual(g.tanks[0].range, 4)
        self.assertEqual(g.validate(0, Action.upgrade_range()), "range at max")

    def test_capped_sniper_moves_in(self):
        cfg = GameConfig(num_players=2)
        g = Game(cfg, seed=0)
        place(g, [(0, 0), (14, 14)])
        g.tanks[0].range = 4
        bot = make_policy("sniper")
        bot.reset(0, cfg, 0)
        a = bot.act(g.observation(0))
        self.assertEqual(a.type.value, "move")

    def test_style_and_loyalty_are_independent(self):
        for name in ("aggressive/0.3", "sniper/0.75", "random/1", "idle/0"):
            self.assertEqual(make_policy(name).name, name)
        self.assertEqual(make_policy("sniper/loyal").name, "sniper/0.9")
        self.assertEqual(make_policy("sniper/traitor").name, "sniper/0.1")
        self.assertEqual(make_policy("sniper").name, "sniper")
        for bad in ("loyal", "sniper/1.5", "sniper/x"):
            with self.assertRaises(ValueError):
                make_policy(bad)

    def test_loyalty_slides(self):
        from ttt.policies import Loyalty
        lo, mid, hi = Loyalty(0.0), Loyalty(0.5), Loyalty(1.0)
        self.assertGreater(lo.trust_needed, mid.trust_needed)
        self.assertGreater(mid.trust_needed, hi.trust_needed)
        self.assertGreater(lo.stab_at, hi.stab_at)
        self.assertGreater(lo.max_teams, hi.max_teams)
