"""Scripted players. Real autonomous agents plug in by subclassing Policy.

A policy is asked `act(obs)` on every tick where its tank is alive, awake, and
can do anything (AP for a paid action, or team / draw actions left today). It
returns an Action, None, or WAIT. Team actions (invite, accept, leave, set main,
announce, denounce) take effect at once and don't use the tick; the policy is
then asked again. Of the other actions, at most one per tick happens: if several
players request one, the engine picks one at random and drops the others.

Every policy keeps its own `friendliness` book: a 0-10 score for every other
player (0 = most enemy-like, 10 = most friendly). How it sets those scores is
entirely up to the policy. The only fixed rule: if A kills B, B's score for A
is 0 for good (the engine pins it).

Once destroyed, a policy sits on the jury and is asked `vote(obs)` at the start
of each day: one vote for one living tank (see Policy.vote).

Scripted bots have two independent attributes, written "style/loyalty":
  play style  how it fights: aggressive, sniper, random, idle
  loyalty     how it treats its teams, a sliding scale from 0.0 (backstabber)
              to 1.0 (loyal to the end); "loyal" = 0.9, "traitor" = 0.1, and
              "solo" = no diplomacy at all
e.g. "sniper/0.7", "aggressive/traitor". A bare style ("sniper") means solo.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, List, Optional, Set

from .config import GameConfig
from .engine import WAIT, Action, ActionType, TEAM_ACTIONS, distance, illegal_reason, legal_actions, move_dirs


class Policy:
    name = "base"

    def reset(self, pid: int, cfg: GameConfig, seed) -> None:
        self.pid = pid
        self.cfg = cfg
        self.rng = random.Random("%s-%d" % (seed, pid))
        self.shots_at: Dict[int, int] = {}  # how many times I've hit each tank
        # My own friendliness scores for the others: 0 = enemy ... 10 = friend. Start neutral.
        self.friendliness: Dict[int, float] = {j: 5.0 for j in range(cfg.num_players) if j != pid}

    def remember(self, obs: dict) -> None:
        """Update memory from the events this player saw since last time."""
        for e in obs["new_events"]:
            if e["type"] == "shoot" and e["player"] == self.pid:
                self.shots_at[e["target"]] = self.shots_at.get(e["target"], 0) + 1

    def act(self, obs: dict) -> Optional[Action]:
        raise NotImplementedError

    # -- jury -----------------------------------------------------------------
    def vote(self, obs: dict) -> Optional[int]:
        """Jury vote (one per day while destroyed): a living tank's id, or None.

        Default: one vote that both helps my friends and hurts my enemies, judged
        by my friendliness book. AP given to tank t helps t, and threatens the
        tanks around t. So each candidate is worth
            how friendly t is   +   0.5 x how hostile the tanks within reach of t are
        (each on a -1..+1 scale from the 0-10 scores). A vote only counts if the
        tank reaches the threshold, so it also leans toward a candidate one vote
        short, and away from one already over it. Abstains if nobody is worth it."""
        f = obs["friendliness"]
        val = lambda i: (f.get(i, 5.0) - 5.0) / 5.0
        living = [t for t in obs["tanks"] if t["id"] != self.pid]
        tally = Counter(obs["jury"]["votes"].values())
        need = obs["jury"]["threshold"]
        reach = self.cfg.max_range or 4
        best, best_score = None, 0.0
        for t in living:
            near = [u for u in living if u["id"] != t["id"] and self.dist(t, u) <= reach]
            threat = sum(-val(u["id"]) for u in near) / len(near) if near else 0.0
            score = val(t["id"]) + 0.5 * threat
            if tally[t["id"]] >= need:
                score -= 0.5      # already getting the AP: my vote is wasted there
            elif tally[t["id"]] == need - 1:
                score += 0.25     # my vote decides it
            score += 1e-6 * self.rng.random()
            if score > best_score:
                best, best_score = t["id"], score
        return best

    # -- helpers --------------------------------------------------------------
    def enemies(self, obs: dict) -> List[dict]:
        return [t for t in obs["tanks"] if t["id"] != self.pid]

    def teammates(self, obs: dict, main_only: bool = False) -> Set[int]:
        """Living players I share a team with (or my main team only)."""
        living = {t["id"] for t in obs["tanks"]}
        teams = obs["teams"][:1] if main_only else obs["teams"]
        return {m for t in teams for m in t["members"] if m != self.pid and m in living}

    def dist(self, a: dict, b: dict) -> int:
        return distance(self.cfg, a["x"], a["y"], b["x"], b["y"])

    def ok(self, obs: dict, a: Action) -> bool:
        return illegal_reason(obs, self.cfg, a) is None


def first_step_toward_range(obs: dict, cfg: GameConfig, foes: List[dict]) -> Optional[tuple]:
    """BFS around obstacles to the nearest square from which some foe is in range.

    Returns the (dx, dy) of the first step, or None if already there / unreachable.
    """
    me, n, r = obs["self"], cfg.board_size, obs["self"]["range"]
    blocked = {(t["x"], t["y"]) for t in obs["tanks"] if t["id"] != me["id"]}

    def goal(x, y):
        return any(distance(cfg, x, y, f["x"], f["y"]) <= r for f in foes)

    start = (me["x"], me["y"])
    if goal(*start):
        return None
    first = {start: None}
    frontier = [start]
    while frontier:
        nxt = []
        for (x, y) in frontier:
            for dx, dy in move_dirs(cfg):
                c = (x + dx, y + dy)
                if c in first or c in blocked or not (0 <= c[0] < n and 0 <= c[1] < n):
                    continue
                first[c] = first[(x, y)] or (dx, dy)
                if goal(*c):
                    return first[c]
                nxt.append(c)
        frontier = nxt
    return None


# =========================================================================== play styles
# A style picks the tick action. `friends` are the tanks the team trait won't shoot.

class Style:
    name = "style"

    def act(self, bot: "Bot", obs: dict, friends: Set[int]):
        raise NotImplementedError

    @staticmethod
    def best_shot(bot: "Bot", obs: dict, friends: Set[int]) -> Optional[Action]:
        """Others' hearts are hidden, so shoot whoever in range I've damaged most."""
        me = obs["self"]
        if me["ap"] < bot.cfg.shoot_cost:
            return None
        targets = [t for t in bot.enemies(obs) if t["id"] not in friends and bot.dist(me, t) <= me["range"]]
        if not targets:
            return None
        return Action.shoot(max(targets, key=lambda t: (bot.shots_at.get(t["id"], 0), bot.rng.random()))["id"])

    @staticmethod
    def approach(bot: "Bot", obs: dict, friends: Set[int]):
        foes = [t for t in bot.enemies(obs) if t["id"] not in friends]
        if not foes:
            return WAIT
        step = first_step_toward_range(obs, bot.cfg, foes)
        if step is not None and bot.ok(obs, Action.move(*step)):
            return Action.move(*step)
        return WAIT


class IdleStyle(Style):
    """Never takes tick actions (its team trait may still do diplomacy)."""
    name = "idle"

    def act(self, bot, obs, friends):
        return WAIT


class RandomStyle(Style):
    """On each tick it can afford something, acts with probability p_act: a random
    legal tick action (never shooting friends)."""
    name = "random"
    p_act = 0.05

    def act(self, bot, obs, friends):
        if obs["self"]["ap"] < 1 and obs["self"]["draw_left"] < 1:
            return WAIT
        if bot.rng.random() > self.p_act:
            return None
        legal = [a for a in legal_actions(obs, bot.cfg) if a.type not in TEAM_ACTIONS
                 and not (a.type is ActionType.SHOOT and a.target in friends)]
        return bot.rng.choice(legal) if legal else None


class AggressiveStyle(Style):
    """Shoots the non-friend in range it has damaged most; otherwise closes in on the nearest one."""
    name = "aggressive"

    def act(self, bot, obs, friends):
        if obs["self"]["ap"] < 1:
            return WAIT
        return self.best_shot(bot, obs, friends) or self.approach(bot, obs, friends)


class SniperStyle(Style):
    """Stays put and saves AP to upgrade range until a non-friend is in range, then
    shoots. Once range is maxed out and nobody is in reach, it moves in."""
    name = "sniper"

    def act(self, bot, obs, friends):
        me, cfg = obs["self"], bot.cfg
        if me["ap"] < 1:
            return WAIT
        shot = self.best_shot(bot, obs, friends)
        if shot:
            return shot
        foes = [t for t in bot.enemies(obs) if t["id"] not in friends]
        if not foes:
            return WAIT
        capped = cfg.max_range is not None and me["range"] >= cfg.max_range
        if capped:
            return self.approach(bot, obs, friends)
        if me["ap"] >= cfg.upgrade_range_cost:
            return Action.upgrade_range()
        return WAIT  # saving up


STYLES: Dict[str, type] = {s.name: s for s in (IdleStyle, RandomStyle, AggressiveStyle, SniperStyle)}


# =========================================================================== team behaviour
# How a bot treats teams, set by its loyalty (0.0 .. 1.0), or None for "solo".

class Loyalty:
    """Diplomacy and teammate treatment on a sliding scale.

    loyalty 1.0: recruits its neighbours, announces its team honestly, never
    shoots a teammate it still trusts, shares AP, offers a draw once only
    teammates are left, and walks away from a team whose member killed another.
    loyalty 0.0: joins every team that asks, recruits widely, pads announcements
    with lies, shoots teammates it isn't sure of, stabs everyone in the endgame,
    and never offers a draw. Values in between interpolate."""

    def __init__(self, level: float):
        self.L = min(1.0, max(0.0, level))

    # tuning, as functions of loyalty
    @property
    def reach(self) -> int:            # invite / accept tanks within this distance
        return 4 + round(2 * (1 - self.L))

    @property
    def max_team(self) -> int:         # stop recruiting once the main team is this big
        return 4 + round(2 * (1 - self.L))

    @property
    def max_teams(self) -> int:        # how many teams it is willing to be in
        return 2 + round(4 * (1 - self.L))

    @property
    def trust_needed(self) -> float:   # teammates scored below this are fair game
        return 2.0 + 5.0 * (1 - self.L)

    @property
    def stab_at(self) -> int:          # with this many tanks left (or fewer), stab everyone
        return round(1 + 5 * (1 - self.L))

    @property
    def patience(self) -> float:       # days to wait for teammates to accept a draw
        return 1 + 4 * self.L

    def friends(self, bot: "Bot", obs: dict) -> Set[int]:
        mates = bot.teammates(obs)
        others = {t["id"] for t in bot.enemies(obs)}
        if others and others <= mates:            # only teammates left
            if self.L < 0.5:
                return set()                      # time to stab
            if bot.peace_since is None:
                bot.peace_since = obs["tick"]
            if obs["tick"] - bot.peace_since >= self.patience * bot.cfg.ap_interval:
                return {t["id"] for t in bot.enemies(obs) if t["id"] in mates and t["draw_offer"]}
            return mates
        bot.peace_since = None
        if len(obs["tanks"]) <= self.stab_at:
            return set()
        return {m for m in mates if bot.friendliness[m] >= self.trust_needed}

    def diplomacy(self, bot: "Bot", obs: dict) -> Optional[Action]:
        me = obs["self"]
        pos = {t["id"]: t for t in obs["tanks"]}
        mates = bot.teammates(obs)
        # A teammate killed another member of the team: (loyal bots) walk away from it.
        for k in bot.pending_betrayals:
            for team in obs["teams"]:
                if k["killer"] in team["members"] and k["victim"] in team["members"] and k["killer"] != bot.pid:
                    bot.pending_betrayals = []
                    return Action.leave(team["id"])
        bot.pending_betrayals = []
        for bad in sorted(bot.disowned & set(obs["claims"][bot.pid])):
            return Action.denounce(bad)
        # Accept invites from tanks it likes, or nearby ones, or (disloyal) anyone.
        for inv in sorted(obs["invites"], key=lambda i: (i["team"] is None, -bot.friendliness[i["from"]])):
            frm = pos.get(inv["from"])
            if frm is None or inv["from"] in bot.disowned or len(obs["teams"]) >= self.max_teams:
                continue
            liked = bot.friendliness[inv["from"]] >= 6
            near = bot.dist(me, frm) <= self.reach
            if liked or near or self.L < 0.5:
                return Action.accept(inv["id"])
        # Recruit nearby tanks it doesn't distrust into the main team.
        main = obs["teams"][0] if obs["teams"] else None
        if main is None or len(bot.teammates(obs, main_only=True)) + 1 < self.max_team:
            cands = sorted((t for t in bot.enemies(obs) if t["id"] not in mates and bot.friendliness[t["id"]] >= 4),
                           key=lambda t: (bot.dist(me, t), -bot.friendliness[t["id"]], t["id"]))
            for t in cands[:2]:
                if bot.dist(me, t) > self.reach:
                    break
                a = Action.invite(t["id"], main["id"] if main else None)
                if bot.ok(obs, a):
                    return a
        # Announce the main team (and, the less loyal, an alliance it doesn't have).
        unannounced = bot.teammates(obs, main_only=True) - set(obs["claims"][bot.pid]) - bot.disowned
        if unannounced:
            allies = set(unannounced)
            fake = [t["id"] for t in bot.enemies(obs) if t["id"] not in mates]
            if fake and bot.rng.random() < 0.6 * (1 - self.L):
                kills = Counter(k["killer"] for k in obs["kills"])
                allies.add(max(fake, key=lambda i: (kills[i], bot.rng.random())))
            return Action.announce(*allies)
        return None

    def on_betrayal(self, bot: "Bot", kill: dict) -> None:
        """A member of one of my teams killed another member (public)."""
        if bot.rng.random() < self.L:
            bot.pending_betrayals.append(kill)
            bot.disowned.add(kill["killer"])

    def tick(self, bot: "Bot", obs: dict, friends: Set[int]) -> Optional[Action]:
        me = obs["self"]
        others = {t["id"] for t in bot.enemies(obs)}
        mates = bot.teammates(obs)
        if (self.L >= 0.5 and others and others <= mates and not me["draw_offer"]
                and bot.ok(obs, Action.offer_draw())):
            return Action.offer_draw()
        in_range = [t for t in bot.enemies(obs) if bot.dist(me, t) <= me["range"]]
        foes_in_range = [t for t in in_range if t["id"] not in friends]
        mates_in_range = [t for t in in_range if t["id"] in friends]
        if not foes_in_range and mates_in_range and me["ap"] >= 2 and bot.rng.random() < 0.4 * self.L:
            best = max(mates_in_range, key=lambda t: bot.friendliness[t["id"]])
            return Action.give_ap(best["id"], 1)
        return None


LOYALTY_ALIASES = {"loyal": 0.9, "traitor": 0.1}


# =========================================================================== bots

class Bot(Policy):
    """A scripted player = play style + loyalty (or solo).

    Its friendliness book is its own heuristic reading of what it has seen:
    teaming up, gifts and friendly announcements raise a score; leaving its
    team, disowning it, killing its teammates, or killing a publicly claimed
    ally lowers one; when it is hit without knowing by whom, it grows a little
    suspicious of every tank that could have reached it."""

    def __init__(self, style: str = "sniper", loyalty: Optional[float] = None):
        self.style = STYLES[style]()
        self.loyalty = Loyalty(loyalty) if loyalty is not None else None
        self.name = style if loyalty is None else "%s/%g" % (style, loyalty)

    def reset(self, pid, cfg, seed):
        super().reset(pid, cfg, seed)
        self.peace_since: Optional[int] = None
        self.disowned: Set[int] = set()
        self.pending_betrayals: List[dict] = []
        self.ever_claimed: Dict[int, Set[int]] = {}
        self.my_teams: Dict[int, List[int]] = {}

    def bump(self, who: int, delta: float) -> None:
        if who in self.friendliness:
            self.friendliness[who] = min(10.0, max(0.0, self.friendliness[who] + delta))

    def remember(self, obs):
        super().remember(obs)
        me = obs["self"]
        living = obs["tanks"]
        teams = {t["id"]: t["members"] for t in obs["teams"]}
        main = obs["teams"][0]["id"] if obs["teams"] else None
        for e in obs["new_events"]:
            t, p = e["type"], e.get("player")
            if t == "join":
                if p == self.pid:
                    for m in e["members"]:
                        if m != self.pid:
                            self.bump(m, 3.0 if e["team"] == main else 2.0)
                else:
                    self.bump(p, 1.5)
            elif t == "leave" and p != self.pid:
                self.bump(p, -2.0)
            elif t == "invite" and e["target"] == self.pid:
                self.bump(p, 0.5)
            elif t == "received_ap" and "from" in e:
                self.bump(e["from"], 1.0 * e["amount"])
            elif t == "announce":
                self.ever_claimed.setdefault(p, set()).update(e["allies"])
                if self.pid in e["allies"]:
                    self.bump(p, 0.5)
            elif t == "denounce" and e["target"] == self.pid:
                self.bump(p, -1.5)
            elif t == "hit" and p == self.pid:
                if "by" in e:
                    self.bump(e["by"], -3.0)
                else:
                    reach = self.cfg.max_range or 4
                    suspects = [u["id"] for u in living if u["id"] != self.pid and self.dist(me, u) <= reach]
                    for s in suspects:
                        self.bump(s, -2.0 / len(suspects))
            elif t == "death":
                k, v = e["killer"], p
                if any(v in m and k != self.pid for m in teams.values()):
                    self.bump(k, -3.0)
                    if self.loyalty is not None and any(k in m and v in m for m in teams.values()):
                        self.loyalty.on_betrayal(self, {"killer": k, "victim": v})
                if v in self.ever_claimed.get(k, ()):
                    self.bump(k, -2.0)   # killed a tank it publicly called an ally: not to be trusted

    def act(self, obs):
        self.remember(obs)
        if self.loyalty is None:
            return self.style.act(self, obs, set())
        if obs["self"]["team_left"] > 0:
            a = self.loyalty.diplomacy(self, obs)
            if a is not None:
                return a
        friends = self.loyalty.friends(self, obs)
        a = self.loyalty.tick(self, obs, friends)
        if a is not None:
            return a
        return self.style.act(self, obs, friends)

    def vote(self, obs):
        self.remember(obs)
        return super().vote(obs)


def make_policy(name: str) -> Policy:
    """"style/loyalty" (e.g. "sniper/0.7", "sniper/loyal"), a bare style (solo),
    or "rl:<checkpoint.pt>" for a trained agent."""
    if name.startswith("rl:"):
        from .rl.agent import RLPolicy  # imports torch only when needed
        return RLPolicy.from_path(name[3:])
    style, _, trait = name.partition("/")
    loyalty: Optional[float]
    if trait in ("", "solo"):
        loyalty = None
    elif trait in LOYALTY_ALIASES:
        loyalty = LOYALTY_ALIASES[trait]
    else:
        try:
            loyalty = float(trait)
        except ValueError:
            loyalty = -1.0
    if style not in STYLES or (loyalty is not None and not 0.0 <= loyalty <= 1.0):
        raise ValueError("unknown policy %r: use style/loyalty with style in %s and loyalty a number "
                         "from 0 to 1 (or loyal, traitor, solo)" % (name, sorted(STYLES)))
    return Bot(style, loyalty)
