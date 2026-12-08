"""Core rules: state, actions, legality, and state transitions."""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .config import GameConfig


class ActionType(str, Enum):
    MOVE = "move"
    SHOOT = "shoot"
    GIVE_AP = "give_ap"
    UPGRADE_RANGE = "upgrade_range"
    ADD_HEART = "add_heart"
    OFFER_DRAW = "offer_draw"        # 0 AP, uses the tick's action; public
    WITHDRAW_DRAW = "withdraw_draw"  # 0 AP, uses the tick's action; public
    # Team actions: 0 AP, any distance, instant (don't use the tick's action).
    INVITE = "invite"                # private: only you and the invitee know
    ACCEPT = "accept"                # join the team; only its members learn of it
    LEAVE = "leave"                  # leave a team; only its members learn of it
    SET_MAIN = "set_main"            # make one of your teams your main (rank 1) team; private
    ANNOUNCE = "announce"            # public claim "I am allied with ..." (true or not)
    DENOUNCE = "denounce"            # public retraction of such a claim


TEAM_ACTIONS = frozenset({
    ActionType.INVITE, ActionType.ACCEPT, ActionType.LEAVE, ActionType.SET_MAIN,
    ActionType.ANNOUNCE, ActionType.DENOUNCE,
})
DRAW_ACTIONS = frozenset({ActionType.OFFER_DRAW, ActionType.WITHDRAW_DRAW})
FREE_ACTIONS = TEAM_ACTIONS | DRAW_ACTIONS


def is_team_action(a) -> bool:
    return isinstance(a, Action) and a.type in TEAM_ACTIONS


class Wait:
    """Return WAIT from Policy.act to sleep until you see something happen
    (any event visible to you, including the next AP grant)."""

    def __repr__(self) -> str:
        return "WAIT"


WAIT = Wait()


@dataclass(frozen=True)
class Action:
    type: ActionType
    dx: int = 0
    dy: int = 0
    target: Optional[int] = None
    amount: int = 0
    team: Optional[int] = None       # INVITE (None = start a new team), LEAVE, SET_MAIN
    invite_id: Optional[int] = None  # ACCEPT
    members: Tuple[int, ...] = ()    # ANNOUNCE

    @staticmethod
    def move(dx: int, dy: int) -> "Action":
        return Action(ActionType.MOVE, dx=dx, dy=dy)

    @staticmethod
    def shoot(target: int) -> "Action":
        return Action(ActionType.SHOOT, target=target)

    @staticmethod
    def give_ap(target: int, amount: int = 1) -> "Action":
        return Action(ActionType.GIVE_AP, target=target, amount=amount)

    @staticmethod
    def upgrade_range() -> "Action":
        return Action(ActionType.UPGRADE_RANGE)

    @staticmethod
    def add_heart() -> "Action":
        return Action(ActionType.ADD_HEART)

    @staticmethod
    def offer_draw() -> "Action":
        return Action(ActionType.OFFER_DRAW)

    @staticmethod
    def withdraw_draw() -> "Action":
        return Action(ActionType.WITHDRAW_DRAW)

    @staticmethod
    def invite(target: int, team: Optional[int] = None) -> "Action":
        """Invite `target` into one of your teams, or (team=None) into a new team with you."""
        return Action(ActionType.INVITE, target=target, team=team)

    @staticmethod
    def accept(invite: int) -> "Action":
        return Action(ActionType.ACCEPT, invite_id=invite)

    @staticmethod
    def leave(team: int) -> "Action":
        return Action(ActionType.LEAVE, team=team)

    @staticmethod
    def set_main(team: int) -> "Action":
        return Action(ActionType.SET_MAIN, team=team)

    @staticmethod
    def announce(*members: int) -> "Action":
        return Action(ActionType.ANNOUNCE, members=tuple(sorted(set(members))))

    @staticmethod
    def denounce(target: int) -> "Action":
        return Action(ActionType.DENOUNCE, target=target)

    def to_dict(self) -> dict:
        d: dict = {"type": self.type.value}
        if self.type is ActionType.MOVE:
            d.update(dx=self.dx, dy=self.dy)
        if self.target is not None:
            d["target"] = self.target
        if self.type is ActionType.GIVE_AP:
            d["amount"] = self.amount
        if self.type in (ActionType.INVITE, ActionType.LEAVE, ActionType.SET_MAIN):
            d["team"] = self.team
        if self.invite_id is not None:
            d["invite"] = self.invite_id
        if self.members:
            d["members"] = list(self.members)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Action":
        return Action(
            ActionType(d["type"]),
            dx=d.get("dx", 0),
            dy=d.get("dy", 0),
            target=d.get("target"),
            amount=d.get("amount", 0),
            team=d.get("team"),
            invite_id=d.get("invite"),
            members=tuple(d.get("members", ())),
        )


@dataclass
class Tank:
    id: int
    x: int
    y: int
    hearts: int
    ap: int
    range: int
    alive: bool = True
    draw_offer: bool = False
    team_left: int = 0   # team actions left today
    draw_left: int = 0   # draw offers / withdrawals left today

    def to_dict(self) -> dict:
        return {"id": self.id, "x": self.x, "y": self.y, "hearts": self.hearts, "ap": self.ap,
                "range": self.range, "alive": self.alive, "draw_offer": self.draw_offer,
                "team_left": self.team_left, "draw_left": self.draw_left}


# ---------------------------------------------------------------------------
# Pure rule helpers (work on observation dicts, so agents can use them too)
# ---------------------------------------------------------------------------

def distance(cfg: GameConfig, ax: int, ay: int, bx: int, by: int) -> int:
    dx, dy = abs(ax - bx), abs(ay - by)
    if cfg.range_metric == "manhattan":
        return dx + dy
    return max(dx, dy)


def move_dirs(cfg: GameConfig) -> List[Tuple[int, int]]:
    if cfg.diagonal_moves:
        return [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
    return [(1, 0), (-1, 0), (0, 1), (0, -1)]


def action_cost(cfg: GameConfig, a: Action) -> int:
    return {
        ActionType.MOVE: cfg.move_cost,
        ActionType.SHOOT: cfg.shoot_cost,
        ActionType.GIVE_AP: a.amount,
        ActionType.UPGRADE_RANGE: cfg.upgrade_range_cost,
        ActionType.ADD_HEART: cfg.add_heart_cost,
    }.get(a.type, 0)  # free actions cost 0 AP


def min_action_cost(cfg: GameConfig) -> int:
    """Cheapest AP-spending action (giving AP always costs at least 1). Free
    actions are limited per day instead (team_actions_per_day, draw_actions_per_day)."""
    return min(cfg.move_cost, cfg.shoot_cost, cfg.upgrade_range_cost, cfg.add_heart_cost, 1)


def illegal_reason(obs: dict, cfg: GameConfig, a: Action) -> Optional[str]:
    """Return None if `a` is legal for the observing player, else a reason string.

    Legality depends only on the player's own state and the positions of living
    tanks (public information), so agents can check it from their observation.
    `obs["tanks"]` lists living tanks only; destroyed tanks are removed from play.
    """
    me = obs["self"]
    if not me["alive"]:
        return "dead"
    if a.type in TEAM_ACTIONS and me["team_left"] < 1:
        return "no team actions left today"
    if a.type in DRAW_ACTIONS and me["draw_left"] < 1:
        return "no draw actions left today"
    if a.type in FREE_ACTIONS:
        return _diplomacy_reason(obs, cfg, a)
    cost = action_cost(cfg, a)
    n = cfg.board_size

    if a.type is ActionType.MOVE:
        if (a.dx, a.dy) not in move_dirs(cfg):
            return "bad direction"
        nx, ny = me["x"] + a.dx, me["y"] + a.dy
        if not (0 <= nx < n and 0 <= ny < n):
            return "off board"
        for t in obs["tanks"]:
            if t["id"] != me["id"] and (t["x"], t["y"]) == (nx, ny):
                return "square occupied"

    elif a.type in (ActionType.SHOOT, ActionType.GIVE_AP):
        if a.target == me["id"]:
            return "cannot target yourself"
        tgt = next((t for t in obs["tanks"] if t["id"] == a.target), None)
        if tgt is None:
            return "no such living tank"
        if distance(cfg, me["x"], me["y"], tgt["x"], tgt["y"]) > me["range"]:
            return "out of range"
        if a.type is ActionType.GIVE_AP and a.amount < 1:
            return "amount must be >= 1"

    elif a.type is ActionType.UPGRADE_RANGE:
        if cfg.max_range is not None and me["range"] >= cfg.max_range:
            return "range at max"

    elif a.type is ActionType.ADD_HEART:
        if cfg.max_hearts is not None and me["hearts"] >= cfg.max_hearts:
            return "hearts at max"

    if me["ap"] < cost:
        return "not enough AP (have %d, need %d)" % (me["ap"], cost)
    return None


def _diplomacy_reason(obs: dict, cfg: GameConfig, a: Action) -> Optional[str]:
    me = obs["self"]
    living = {t["id"] for t in obs["tanks"]}
    my_teams = {t["id"]: t for t in obs["teams"]}

    if a.type is ActionType.OFFER_DRAW:
        if me["draw_offer"]:
            return "already offering a draw"
        if cfg.draw_max_alive is not None and len(obs["tanks"]) > cfg.draw_max_alive:
            return "too many tanks left for a draw (max %d)" % cfg.draw_max_alive
    elif a.type is ActionType.WITHDRAW_DRAW:
        if not me["draw_offer"]:
            return "no draw offer to withdraw"
    elif a.type is ActionType.INVITE:
        if a.target == me["id"] or a.target not in living:
            return "no such living tank"
        if a.team is not None:
            if a.team not in my_teams:
                return "not your team"
            if a.target in my_teams[a.team]["members"]:
                return "already a member"
        if any(s["to"] == a.target and s["team"] == a.team for s in obs["sent"]):
            return "already invited"
    elif a.type is ActionType.ACCEPT:
        inv = next((i for i in obs["invites"] if i["id"] == a.invite_id), None)
        if inv is None:
            return "no such invite"
        if inv["team"] is not None and inv["team"] in my_teams:
            return "already a member"
    elif a.type is ActionType.LEAVE:
        if a.team not in my_teams:
            return "not your team"
    elif a.type is ActionType.SET_MAIN:
        if a.team not in my_teams:
            return "not your team"
        if my_teams[a.team]["rank"] == 1:
            return "already your main team"
    elif a.type is ActionType.ANNOUNCE:
        if not a.members:
            return "announce at least one ally"
        if any(m == me["id"] or m not in living for m in a.members):
            return "allies must be other living tanks"
        if set(a.members) <= set(obs["claims"][me["id"]]):
            return "already announced"
    elif a.type is ActionType.DENOUNCE:
        if a.target not in obs["claims"][me["id"]]:
            return "you have not announced an alliance with them"
    return None


def legal_actions(obs: dict, cfg: GameConfig) -> List[Action]:
    me = obs["self"]
    if not me["alive"]:
        return []
    others = [t["id"] for t in obs["tanks"] if t["id"] != me["id"]]
    cands: List[Action] = [Action.move(dx, dy) for dx, dy in move_dirs(cfg)]
    cands += [Action.shoot(o) for o in others]
    cands += [Action.upgrade_range(), Action.add_heart()]
    if me["draw_left"] > 0:
        cands += [Action.offer_draw(), Action.withdraw_draw()]
    if me["team_left"] > 0:
        for team in [None] + [t["id"] for t in obs["teams"]]:
            cands += [Action.invite(o, team) for o in others]
        cands += [Action.accept(i["id"]) for i in obs["invites"]]
        cands += [Action.leave(t["id"]) for t in obs["teams"]]
        cands += [Action.set_main(t["id"]) for t in obs["teams"]]
        cands += [Action.announce(o) for o in others]
        cands += [Action.denounce(o) for o in obs["claims"][me["id"]]]
    out = [a for a in cands if illegal_reason(obs, cfg, a) is None]
    # Giving AP: target legality doesn't depend on amount, so check once per target.
    for t in obs["tanks"]:
        if t["id"] != me["id"] and illegal_reason(obs, cfg, Action.give_ap(t["id"], 1)) is None:
            out.extend(Action.give_ap(t["id"], k) for k in range(1, me["ap"] + 1))
    return out


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

# Who can see an event: ALL, or a list of player ids ([] = nobody, i.e. god view only).
ALL = "all"


class Game:
    """Full (god's-eye) game state plus the stream of events and who saw each one.

    Information model:
      * public: every living tank's position (so all movement), the AP schedule,
        kills (who killed whom), draw offers, and public announcements (claims of
        alliance, which may be lies).
      * private: your own hearts / AP / range and your own actions; being hit
        (not by whom, unless cfg.reveal_shooter_to_victim); AP gifted to you;
        invites between two players; the rosters of the teams you are in (but
        not how your teammates rank those teams); your own team priorities.
      * jury: only destroyed players see the votes; a tank awarded AP by the
        jury learns that it was.
      * friendliness: each player's own 0-10 score for every other player is
        private to it (god view sees all).
      * hidden from everyone but the log: contention, betrayals (shooting a
        player you share a team with), each jury round's tally.

    Teams: any player can be in any number of teams. Each player ranks its own
    teams; rank 1 is its main team. Membership is not binding: nothing stops
    you shooting a teammate. Team actions don't use ticks: the runner applies them
    immediately (up to cfg.team_actions_per_day per player per day). Destroyed
    players stay on their teams' rosters and sit on the jury.
    """

    def __init__(self, cfg: GameConfig, seed: Optional[int] = None):
        self.cfg = cfg
        self.seed = seed
        self.rng = random.Random(seed)
        self.tick = 0
        n = cfg.board_size
        if cfg.num_players > n * n:
            raise ValueError("more players than squares")
        cells = self.rng.sample(range(n * n), cfg.num_players)
        self.tanks: List[Tank] = [
            Tank(i, c % n, c // n, cfg.starting_hearts, cfg.starting_ap, cfg.starting_range,
                 team_left=cfg.team_actions_per_day, draw_left=cfg.draw_actions_per_day)
            for i, c in enumerate(cells)
        ]
        self.death_order: List[int] = []
        self.kills: List[dict] = []          # public kill feed
        self.events: List[dict] = []         # every event, tagged with tick + visibility
        self._cursor = [0] * cfg.num_players  # per-player read position in self.events
        # diplomacy
        self.teams: Dict[int, List[int]] = {}                             # team id -> members (sorted)
        self.priority: List[List[int]] = [[] for _ in range(cfg.num_players)]  # each player's teams, main first
        self.invites: Dict[int, dict] = {}                                # invite id -> {id, from, to, team, tick}
        self.claims: List[Set[int]] = [set() for _ in range(cfg.num_players)]  # public "allied with" claims
        self.jury_votes: Dict[int, int] = {}                              # juror -> target, today
        # friendliness[a][b]: a's own score for b, 0 (enemy) .. 10 (friend). Set by a's policy.
        P = cfg.num_players
        self.friendliness: List[Dict[int, float]] = [{b: 5.0 for b in range(P) if b != a} for a in range(P)]
        self.locked: List[Set[int]] = [set() for _ in range(P)]   # scores pinned at 0 (your killer)
        self._next_team = 0
        self._next_invite = 0

    # -- queries --------------------------------------------------------------
    def living(self) -> List[Tank]:
        return [t for t in self.tanks if t.alive]

    def jurors(self) -> List[int]:
        return [t.id for t in self.tanks if not t.alive]

    @property
    def draw_agreed(self) -> bool:
        alive = self.living()
        return len(alive) >= 2 and all(t.draw_offer for t in alive)

    @property
    def over(self) -> bool:
        return len(self.living()) <= 1 or self.draw_agreed

    @property
    def winner(self) -> Optional[int]:
        alive = self.living()
        return alive[0].id if len(alive) == 1 else None

    def shared_teams(self, a: int, b: int) -> List[int]:
        """Teams that both a and b are in, in a's priority order."""
        return [tid for tid in self.priority[a] if b in self.teams[tid]]

    def main_team(self, pid: int) -> Optional[int]:
        return self.priority[pid][0] if self.priority[pid] else None

    def view(self, pid: int) -> dict:
        """What player `pid` can currently see (no event history)."""
        alive = self.tanks[pid].alive
        jurors = self.jurors()
        return {
            "tick": self.tick,
            "self": self.tanks[pid].to_dict(),
            "tanks": [{"id": t.id, "x": t.x, "y": t.y, "draw_offer": t.draw_offer} for t in self.living()],
            "kills": list(self.kills),
            "friendliness": dict(self.friendliness[pid]),   # my own scores for the others
            "next_ap_tick": (self.tick // self.cfg.ap_interval + 1) * self.cfg.ap_interval,
            "teams": [{"id": tid, "members": list(self.teams[tid]), "rank": r + 1}
                      for r, tid in enumerate(self.priority[pid])],
            "invites": [{"id": i["id"], "from": i["from"], "team": i["team"],
                         "members": list(self.teams[i["team"]]) if i["team"] is not None else [i["from"]]}
                        for i in self.invites.values() if i["to"] == pid] if alive else [],
            "sent": [{"id": i["id"], "to": i["to"], "team": i["team"]}
                     for i in self.invites.values() if i["from"] == pid] if alive else [],
            "claims": [sorted(c) for c in self.claims],
            "jury": {
                "jurors": jurors,
                "threshold": self.cfg.jury_threshold,
                # only the jury sees the votes
                "votes": dict(self.jury_votes) if not alive else {},
            },
        }

    def observation(self, pid: int) -> dict:
        """view() plus the events `pid` saw since their previous observation."""
        obs = self.view(pid)
        new = self.events[self._cursor[pid]:]
        self._cursor[pid] = len(self.events)
        obs["new_events"] = [strip_meta(e) for e in new if can_see(e, pid)]
        return obs

    def snapshot(self) -> dict:
        return {
            "tick": self.tick,
            "tanks": [t.to_dict() for t in self.tanks],
            "teams": {str(k): v for k, v in self.teams.items()},
            "priority": [list(p) for p in self.priority],
            "claims": [sorted(c) for c in self.claims],
            "invites": [dict(i) for i in self.invites.values()],
            "jury_votes": {str(k): v for k, v in self.jury_votes.items()},
            "friendliness": [[None if a == b else round(self.friendliness[a][b], 1)
                              for b in range(len(self.tanks))] for a in range(len(self.tanks))],
        }

    def placements(self) -> List[int]:
        """Player ids from 1st place to last. Survivors ranked by hearts."""
        alive = sorted(self.living(), key=lambda t: -t.hearts)
        return [t.id for t in alive] + list(reversed(self.death_order))

    # -- events ---------------------------------------------------------------
    def emit(self, event: dict, visible_to, view_only: bool = False) -> dict:
        """Record an event. view_only events are the per-player version of
        something the god view already shows (e.g. "you were hit")."""
        event = dict(event, tick=self.tick, visible_to=visible_to)
        if view_only:
            event["view_only"] = True
        self.events.append(event)
        return event

    # -- transitions ----------------------------------------------------------
    def validate(self, pid: int, a: Action) -> Optional[str]:
        return illegal_reason(self.view(pid), self.cfg, a)

    def grant_ap(self) -> None:
        ids = []
        for t in self.living():
            t.ap += self.cfg.ap_per_grant
            t.team_left = self.cfg.team_actions_per_day
            t.draw_left = self.cfg.draw_actions_per_day
            ids.append(t.id)
        self.emit({"type": "ap_grant", "amount": self.cfg.ap_per_grant, "players": ids}, ALL)

    def apply(self, pid: int, a: Action) -> None:
        """Apply a legal action and emit its events."""
        reason = self.validate(pid, a)
        if reason is not None:
            raise ValueError("illegal action for %d: %s (%s)" % (pid, a.to_dict(), reason))
        cfg = self.cfg
        me = self.tanks[pid]
        me.ap -= action_cost(cfg, a)
        if a.type in TEAM_ACTIONS:
            me.team_left -= 1
        elif a.type in DRAW_ACTIONS:
            me.draw_left -= 1

        if a.type is ActionType.MOVE:
            frm = [me.x, me.y]
            me.x += a.dx
            me.y += a.dy
            self.emit({"type": "move", "player": pid, "from": frm, "to": [me.x, me.y]}, ALL)

        elif a.type is ActionType.SHOOT:
            tgt = self.tanks[a.target]
            shared = self.shared_teams(pid, tgt.id)
            tgt.hearts = max(0, tgt.hearts - cfg.shoot_damage)
            shot = {"type": "shoot", "player": pid, "target": tgt.id}
            if shared:
                shot["teammate"] = True
            self.emit(shot, [pid])
            hit = {"type": "hit", "player": tgt.id, "hearts": tgt.hearts}
            if cfg.reveal_shooter_to_victim:
                hit["by"] = pid
            self.emit(hit, [tgt.id], view_only=True)
            if tgt.hearts == 0:
                self._destroy(tgt, pid)
            if shared:
                self.emit({"type": "betrayal", "player": pid, "target": tgt.id, "teams": shared,
                           "kill": not tgt.alive}, [])

        elif a.type is ActionType.GIVE_AP:
            self.tanks[a.target].ap += a.amount
            gift = {"type": "give_ap", "player": pid, "target": a.target, "amount": a.amount}
            if self.shared_teams(pid, a.target):
                gift["teammate"] = True
            self.emit(gift, [pid])
            got = {"type": "received_ap", "player": a.target, "amount": a.amount}
            if cfg.reveal_gift_sender:
                got["from"] = pid
            self.emit(got, [a.target], view_only=True)

        elif a.type is ActionType.UPGRADE_RANGE:
            me.range += 1
            self.emit({"type": "upgrade_range", "player": pid, "range": me.range}, [pid])

        elif a.type is ActionType.ADD_HEART:
            me.hearts += 1
            self.emit({"type": "add_heart", "player": pid, "hearts": me.hearts}, [pid])

        elif a.type is ActionType.OFFER_DRAW:
            me.draw_offer = True
            alive = self.living()
            self.emit({"type": "offer_draw", "player": pid,
                       "offers": sum(t.draw_offer for t in alive), "alive": len(alive)}, ALL)
            if self.draw_agreed:
                self.emit({"type": "draw", "players": [t.id for t in alive]}, ALL)

        elif a.type is ActionType.WITHDRAW_DRAW:
            me.draw_offer = False
            self.emit({"type": "withdraw_draw", "player": pid}, ALL)

        elif a.type is ActionType.INVITE:
            iid = self._next_invite
            self._next_invite += 1
            self.invites[iid] = {"id": iid, "from": pid, "to": a.target, "team": a.team, "tick": self.tick}
            members = list(self.teams[a.team]) if a.team is not None else [pid]
            self.emit({"type": "invite", "player": pid, "target": a.target, "team": a.team,
                       "members": members, "invite": iid}, [pid, a.target])

        elif a.type is ActionType.ACCEPT:
            inv = self.invites.pop(a.invite_id)
            tid, new = inv["team"], inv["team"] is None
            if new:
                tid = self._next_team
                self._next_team += 1
                self.teams[tid] = [inv["from"]]
                self.priority[inv["from"]].append(tid)
            self.teams[tid] = sorted(self.teams[tid] + [pid])
            self.priority[pid].append(tid)
            # other invites into the same team are now moot
            for k in [k for k, i in self.invites.items() if i["to"] == pid and i["team"] == tid]:
                del self.invites[k]
            self.emit({"type": "join", "player": pid, "team": tid, "via": inv["from"], "new": new,
                       "members": list(self.teams[tid])}, list(self.teams[tid]))

        elif a.type is ActionType.LEAVE:
            old = list(self.teams[a.team])
            self.teams[a.team].remove(pid)
            self.priority[pid].remove(a.team)
            for k in [k for k, i in self.invites.items() if i["from"] == pid and i["team"] == a.team]:
                del self.invites[k]
            self.emit({"type": "leave", "player": pid, "team": a.team, "members": list(self.teams[a.team])}, old)
            if not self.teams[a.team]:
                del self.teams[a.team]
                for k in [k for k, i in self.invites.items() if i["team"] == a.team]:
                    del self.invites[k]

        elif a.type is ActionType.SET_MAIN:
            self.priority[pid].remove(a.team)
            self.priority[pid].insert(0, a.team)
            self.emit({"type": "set_main", "player": pid, "team": a.team, "priority": list(self.priority[pid])}, [pid])

        elif a.type is ActionType.ANNOUNCE:
            self.claims[pid].update(a.members)
            self.emit({"type": "announce", "player": pid, "allies": list(a.members),
                       "claims": sorted(self.claims[pid])}, ALL)

        elif a.type is ActionType.DENOUNCE:
            self.claims[pid].discard(a.target)
            self.emit({"type": "denounce", "player": pid, "target": a.target,
                       "claims": sorted(self.claims[pid])}, ALL)

    def _destroy(self, tgt: Tank, killer: int) -> None:
        tgt.alive = False
        self.death_order.append(tgt.id)
        self.kills.append({"tick": self.tick, "victim": tgt.id, "killer": killer})
        self.emit({"type": "death", "player": tgt.id, "killer": killer}, ALL)
        # The one fixed friendliness rule: your killer is your enemy, for good.
        self.friendliness[tgt.id][killer] = 0.0
        self.locked[tgt.id].add(killer)
        # The set of survivors changed, so any standing draw offers lapse.
        if any(t.draw_offer for t in self.tanks):
            for t in self.tanks:
                t.draw_offer = False
            self.emit({"type": "draw_offers_reset"}, ALL)
        lost, tgt.ap = tgt.ap, 0
        tgt.team_left = tgt.draw_left = 0
        if self.cfg.killer_takes_ap and lost:
            self.tanks[killer].ap += lost
            self.emit({"type": "loot", "player": killer, "from": tgt.id, "amount": lost}, [killer])
        # Invites to or from a destroyed player lapse. It stays on its teams' rosters.
        for k in [k for k, i in self.invites.items() if tgt.id in (i["from"], i["to"])]:
            del self.invites[k]

    # -- friendliness ---------------------------------------------------------
    def set_friendliness(self, pid: int, book: Dict[int, float]) -> Dict[int, float]:
        """Record player `pid`'s own friendliness scores (0 = most enemy-like,
        10 = most friendly) for other players. The engine never changes them,
        with one exception: if A killed B, B's score for A is 0, permanently.
        Returns the book as stored."""
        cur = self.friendliness[pid]
        for other, v in book.items():
            if other != pid and 0 <= other < len(self.tanks):
                cur[other] = 0.0 if other in self.locked[pid] else min(10.0, max(0.0, float(v)))
        return cur

    # -- jury -----------------------------------------------------------------
    def vote_reason(self, juror: int, target: int) -> Optional[str]:
        if not self.cfg.jury:
            return "no jury in this game"
        if self.tanks[juror].alive:
            return "only destroyed players sit on the jury"
        if juror in self.jury_votes:
            return "already voted today"
        if not (0 <= target < len(self.tanks)) or not self.tanks[target].alive:
            return "can only vote for a living tank"
        return None

    def cast_vote(self, juror: int, target: int) -> None:
        reason = self.vote_reason(juror, target)
        if reason is not None:
            raise ValueError("illegal vote by %d: %s" % (juror, reason))
        self.jury_votes[juror] = target
        self.emit({"type": "jury_vote", "player": juror, "target": target}, self.jurors())

    def close_jury(self) -> List[int]:
        """Tally today's votes and award AP. Returns the players awarded."""
        tally = _tally(self.jury_votes)
        awarded = []
        if tally:
            self.emit({"type": "jury_round", "tally": {str(k): v for k, v in sorted(tally.items())}}, [])
        jurors = self.jurors()
        for tgt, votes in sorted(tally.items()):
            t = self.tanks[tgt]
            if votes >= self.cfg.jury_threshold and t.alive and self.cfg.jury_award:
                t.ap += self.cfg.jury_award
                awarded.append(tgt)
                self.emit({"type": "jury_award", "player": tgt, "votes": votes, "amount": self.cfg.jury_award},
                          sorted(set(jurors) | {tgt}))
        self.jury_votes = {}
        return awarded


def _tally(votes: Dict[int, int]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for tgt in votes.values():
        out[tgt] = out.get(tgt, 0) + 1
    return out


def can_see(event: dict, pid: int) -> bool:
    v = event["visible_to"]
    return v == ALL or pid in v


def strip_meta(event: dict) -> dict:
    return {k: v for k, v in event.items() if k not in ("visible_to", "view_only")}
