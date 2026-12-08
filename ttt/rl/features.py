"""Turn an observation (plus the agent's own memory) into network inputs, and
network outputs back into game actions.

Action space (fixed size, invalid choices masked out):
    0                    WAIT (sleep until you see something happen)
    1..8                 move in one of 8 directions
    9                    upgrade range
    10                   add heart
    11                   offer draw
    12                   withdraw draw offer
    13 + h*N*N + cell    "head" h aimed at the tank on `cell` (cell = y * N + x):
        shoot        shoot it
        give         give it 1 AP
        invite_main  invite it into my main team (or into a new team, if I have none)
        invite_new   invite it into a new side team with me ("pact"); only if I have a main team
        accept       accept its (newest) invite to me
        leave        leave my highest-priority team that it is also in
        set_main     make a team that I share with it my main team
        announce     publicly claim that I am allied with it (true or not)
        denounce     publicly retract that claim

The network also has a recurrent core (see model.py); the features below are
the per-decision inputs. Hidden information is summarised from what this
player saw: hits it landed, AP traded, who claims what, who killed whom.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ..config import GameConfig
from ..engine import WAIT, Action, Wait, illegal_reason, move_dirs

N_GLOBAL = 13
A_WAIT, A_UPGRADE, A_HEART, A_OFFER, A_WITHDRAW = 0, 9, 10, 11, 12
HEADS = ["shoot", "give", "invite_main", "invite_new", "accept", "leave", "set_main", "announce", "denounce"]
H = {name: i for i, name in enumerate(HEADS)}
PLANES = 20
SCALARS = 26
RECENCY = 200.0  # ticks; time scale for "how recently" features


def action_dim(cfg: GameConfig) -> int:
    return N_GLOBAL + len(HEADS) * cfg.board_size * cfg.board_size


class Memory:
    """What one player remembers over a game, built only from events it saw."""

    def __init__(self, pid: int):
        self.pid = pid
        self.hits_on: Dict[int, int] = {}       # my hits landed on each tank
        self.given: Dict[int, int] = {}         # AP I gave each tank
        self.received: Dict[int, int] = {}      # AP each tank gave me
        self.last_move: Dict[int, int] = {}     # tick each tank last moved
        self.ever_claimed: Dict[int, Set[int]] = {}  # every alliance each tank has ever claimed (public)
        self.hits_taken = 0
        self.last_hit = -10 ** 9
        self.jury_ap = 0

    def update(self, obs: dict) -> None:
        for e in obs["new_events"]:
            t, p = e["type"], e.get("player")
            if t == "move":
                self.last_move[p] = e["tick"]
            elif t == "shoot" and p == self.pid:
                self.hits_on[e["target"]] = self.hits_on.get(e["target"], 0) + 1
            elif t == "hit" and p == self.pid:
                self.hits_taken += 1
                self.last_hit = e["tick"]
            elif t == "give_ap" and p == self.pid:
                self.given[e["target"]] = self.given.get(e["target"], 0) + e["amount"]
            elif t == "received_ap" and p == self.pid and "from" in e:
                self.received[e["from"]] = self.received.get(e["from"], 0) + e["amount"]
            elif t == "announce":
                self.ever_claimed.setdefault(p, set()).update(e["allies"])
            elif t == "jury_award" and p == self.pid:
                self.jury_ap += e["amount"]


def featurize(obs: dict, mem: Memory, cfg: GameConfig) -> Tuple[np.ndarray, np.ndarray]:
    n = cfg.board_size
    me = obs["self"]
    pid = me["id"]
    tick = obs["tick"]
    planes = np.zeros((PLANES, n, n), dtype=np.float32)
    planes[0, me["y"], me["x"]] = 1.0
    r = me["range"]
    if cfg.range_metric == "manhattan":
        ys, xs = np.mgrid[0:n, 0:n]
        planes[2] = (np.abs(xs - me["x"]) + np.abs(ys - me["y"]) <= r)
    else:
        planes[2, max(0, me["y"] - r):me["y"] + r + 1, max(0, me["x"] - r):me["x"] + r + 1] = 1.0

    living = {t["id"] for t in obs["tanks"]}
    teams = obs["teams"]
    main = set(teams[0]["members"]) if teams else set()
    in_teams = [set(t["members"]) for t in teams]
    all_mates = set().union(*in_teams) - {pid} if in_teams else set()
    invites_from = {i["from"] for i in obs["invites"]}
    sent_to = {s["to"] for s in obs["sent"]}
    claims = obs["claims"]
    kills = obs["kills"]
    kill_count: Dict[int, int] = {}
    killed_my_mates: Dict[int, int] = {}
    killed_claimed: Dict[int, int] = {}
    for k in kills:
        a, v = k["killer"], k["victim"]
        kill_count[a] = kill_count.get(a, 0) + 1
        if v in all_mates:
            killed_my_mates[a] = killed_my_mates.get(a, 0) + 1
        if v in mem.ever_claimed.get(a, ()):
            killed_claimed[a] = killed_claimed.get(a, 0) + 1

    for t in obs["tanks"]:
        i, x, y = t["id"], t["x"], t["y"]
        if i == pid:
            continue
        planes[1, y, x] = 1.0
        planes[3, y, x] = mem.hits_on.get(i, 0) / 3.0
        planes[4, y, x] = float(t["draw_offer"])
        planes[5, y, x] = mem.given.get(i, 0) / 3.0
        planes[6, y, x] = mem.received.get(i, 0) / 3.0
        if i in mem.last_move:
            planes[7, y, x] = math.exp(-(tick - mem.last_move[i]) / RECENCY)
        planes[9, y, x] = float(i in main)
        planes[10, y, x] = sum(i in m for m in in_teams[1:]) / 2.0
        planes[11, y, x] = float(i in invites_from)
        planes[12, y, x] = float(i in sent_to)
        planes[13, y, x] = float(pid in claims[i])
        planes[14, y, x] = float(i in claims[pid])
        planes[15, y, x] = len(claims[i]) / 3.0
        planes[16, y, x] = killed_my_mates.get(i, 0)
        planes[17, y, x] = kill_count.get(i, 0) / 3.0
        planes[18, y, x] = killed_claimed.get(i, 0)
        planes[19, y, x] = len(set(claims[i]) & all_mates) / 2.0
    planes[8] = 1.0

    alive = len(obs["tanks"])
    others = living - {pid}
    offers = sum(t["draw_offer"] for t in obs["tanks"])
    draw_ok = cfg.draw_max_alive is None or alive <= cfg.draw_max_alive
    dead_mates = {m for s in in_teams for m in s if m not in living and m != pid}
    capped = cfg.max_range is not None and me["range"] >= cfg.max_range
    scalars = np.array([
        me["hearts"] / 3.0,
        min(me["ap"], 15) / 5.0,
        me["range"] / 5.0,
        alive / cfg.num_players,
        (obs["next_ap_tick"] - tick) / cfg.ap_interval,
        tick / cfg.max_ticks,
        mem.hits_taken / 3.0,
        math.exp(-(tick - mem.last_hit) / RECENCY),
        float(me["draw_offer"]),
        offers / max(1, alive),
        float(draw_ok),
        float(alive == 2),
        len(teams) / 3.0,
        len(main & others) / 5.0,
        len(all_mates & others) / 5.0,
        len(dead_mates) / 5.0,
        len(obs["invites"]) / 3.0,
        len(obs["sent"]) / 3.0,
        me["team_left"] / max(1, cfg.team_actions_per_day),
        me["draw_left"] / max(1, cfg.draw_actions_per_day),
        float(capped),
        len(obs["jury"]["jurors"]) / cfg.num_players,
        mem.jury_ap / 3.0,
        float(bool(others) and others <= all_mates),
        len(claims[pid]) / 3.0,
        len(all_mates & others) / max(1, len(others)),
    ], dtype=np.float32)
    return planes, scalars


# --------------------------------------------------------------------------- actions

def _shared(obs: dict, target: int) -> List[dict]:
    """My teams that `target` is also in, main first."""
    return [t for t in obs["teams"] if target in t["members"]]


def head_action(head: int, target: int, obs: dict) -> Optional[Action]:
    """The game action that head `head` aimed at tank `target` stands for (or None)."""
    name = HEADS[head]
    if name == "shoot":
        return Action.shoot(target)
    if name == "give":
        return Action.give_ap(target, 1)
    if name == "invite_main":
        return Action.invite(target, obs["teams"][0]["id"] if obs["teams"] else None)
    if name == "invite_new":
        return Action.invite(target, None) if obs["teams"] else None
    if name == "accept":
        invs = [i for i in obs["invites"] if i["from"] == target]
        return Action.accept(max(invs, key=lambda i: i["id"])["id"]) if invs else None
    if name == "leave":
        sh = _shared(obs, target)
        return Action.leave(sh[0]["id"]) if sh else None
    if name == "set_main":
        sh = [t for t in _shared(obs, target) if t["rank"] != 1]
        return Action.set_main(sh[0]["id"]) if sh else None
    if name == "announce":
        return Action.announce(target)
    if name == "denounce":
        return Action.denounce(target)
    raise ValueError(head)


GLOBAL_ACTIONS = {A_UPGRADE: Action.upgrade_range(), A_HEART: Action.add_heart(),
                  A_OFFER: Action.offer_draw(), A_WITHDRAW: Action.withdraw_draw()}


def legal_mask(obs: dict, cfg: GameConfig) -> np.ndarray:
    n = cfg.board_size
    nn_ = n * n
    mask = np.zeros(action_dim(cfg), dtype=bool)
    mask[A_WAIT] = True
    me = obs["self"]
    if not me["alive"]:
        return mask
    ok = lambda a: a is not None and illegal_reason(obs, cfg, a) is None
    for i, (dx, dy) in enumerate(move_dirs(cfg)):
        mask[1 + i] = ok(Action.move(dx, dy))
    for idx, a in GLOBAL_ACTIONS.items():
        mask[idx] = ok(a)
    free = me["team_left"] > 0
    for t in obs["tanks"]:
        if t["id"] == me["id"]:
            continue
        cell = t["y"] * n + t["x"]
        for h in range(len(HEADS)):
            if h >= 2 and not free:
                break  # every head from invite_main on is a team action
            mask[N_GLOBAL + h * nn_ + cell] = ok(head_action(h, t["id"], obs))
    return mask


def decode(idx: int, obs: dict, cfg: GameConfig) -> Union[Action, Wait]:
    n = cfg.board_size
    if idx == A_WAIT:
        return WAIT
    if 1 <= idx <= 8:
        return Action.move(*move_dirs(cfg)[idx - 1])
    if idx in GLOBAL_ACTIONS:
        return GLOBAL_ACTIONS[idx]
    head, cell = divmod(idx - N_GLOBAL, n * n)
    x, y = cell % n, cell // n
    target = next(t["id"] for t in obs["tanks"] if (t["x"], t["y"]) == (x, y))
    a = head_action(head, target, obs)
    if a is None:
        raise ValueError("action %d has no meaning here" % idx)
    return a
