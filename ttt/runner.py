"""Tick loop: AP grants, collecting player intents, one action per tick, logging."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from .config import GameConfig
from .engine import ALL, WAIT, Game, is_team_action, min_action_cost
from .policies import Policy
from .scoring import outcome, score


class GameLog:
    """JSONL log: header line, one line per tick where something happened, end line.

    Ticks with no events are not written; their state equals the last logged state.
    """

    def __init__(self, path: Optional[str]):
        self.f = open(path, "w") if path else None

    def write(self, obj: dict) -> None:
        if self.f:
            self.f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def close(self) -> None:
        if self.f:
            self.f.close()


@dataclass
class GameResult:
    seed: Optional[int]
    outcome: str                 # "win" | "draw" | "timeout"
    winner: Optional[int]        # set only for "win"
    survivors: List[int]
    points: List[float]          # per player, see ttt/scoring.py
    ticks: int
    placements: List[int]
    stats: dict = field(default_factory=dict)
    teams: Dict[str, List[int]] = field(default_factory=dict)   # final rosters (god view)
    priority: List[List[int]] = field(default_factory=list)     # each player's teams, main first
    friendliness: List[List[Optional[float]]] = field(default_factory=list)  # [a][b]: a's final score for b
    # (tick, actor, target, kind, amount) for every hit, AP gift and kill, in order (god view)
    interactions: List[tuple] = field(default_factory=list)


STAT_KEYS = ("actions", "team_actions", "contended_ticks", "rejected", "decisions",
             "invites", "joins", "leaves", "announces", "denounces", "ap_gifts", "ap_to_teammates",
             "betrayal_shots", "betrayal_kills", "jury_votes", "jury_awards")


def _count(stats: dict, events: List[dict], inter: List[tuple]) -> None:
    for e in events:
        t = e["type"]
        if t == "shoot":
            inter.append((e["tick"], e["player"], e["target"], "hit", 1))
        elif t == "death":
            inter.append((e["tick"], e["killer"], e["player"], "kill", 1))
        elif t == "give_ap":
            inter.append((e["tick"], e["player"], e["target"], "gift", e["amount"]))
        if t == "invite":
            stats["invites"] += 1
        elif t == "join":
            stats["joins"] += 1
        elif t == "leave":
            stats["leaves"] += 1
        elif t == "announce":
            stats["announces"] += 1
        elif t == "denounce":
            stats["denounces"] += 1
        elif t == "give_ap":
            stats["ap_gifts"] += e["amount"]
            if e.get("teammate"):
                stats["ap_to_teammates"] += e["amount"]
        elif t == "betrayal":
            stats["betrayal_shots"] += 1
            stats["betrayal_kills"] += int(e["kill"])
        elif t == "jury_vote":
            stats["jury_votes"] += 1
        elif t == "jury_award":
            stats["jury_awards"] += 1


def _wake(asleep: Set[int], events: List[dict]) -> None:
    """Sleeping players wake up as soon as they see any event (other than being
    told that their own request was illegal)."""
    for e in events:
        if not asleep:
            return
        if e["type"] == "rejected":
            continue
        if e["visible_to"] == ALL:
            asleep.clear()
        else:
            asleep.difference_update(e["visible_to"])


def run_game(
    cfg: GameConfig,
    policies: Sequence[Policy],
    seed: Optional[int] = None,
    log_path: Optional[str] = None,
) -> GameResult:
    """Play one game.

    A day is cfg.ap_interval ticks. At the start of each day: AP grant, daily
    budgets refill, and the jury votes. Each tick, every living player that
    isn't asleep and can do something is asked `act(observation)`, in random order:
      * a team Action -> applied at once (doesn't use the tick; the player is
                         then asked again, seeing the result)
      * any other Action -> a request to act this tick
      * None          -> do nothing this tick (asked again next tick)
      * WAIT          -> sleep until an event visible to you happens
    At most one request (non-team action) is executed per tick (random tie-break).

    "Can do something" means having AP for a paid action, or team or draw actions
    left today. A player that can't afford a paid action is asked once each time
    it wakes: None counts as WAIT for it.

    Destroyed players sit on the jury: at the start of each day every juror, in
    random order, is asked `vote(obs)` for one living tank (or None), seeing the
    votes already cast. Jury votes don't use the tick's action.

    Friendliness: after every act() / vote() the runner records the policy's own
    `friendliness` dict (0-10 per other player) in the game; the engine only
    pins a victim's score for its killer at 0.
    """
    if len(policies) != cfg.num_players:
        raise ValueError("need %d policies, got %d" % (cfg.num_players, len(policies)))
    game = Game(cfg, seed)
    for pid, p in enumerate(policies):
        p.reset(pid, cfg, seed)

    log = GameLog(log_path)
    log.write({
        "type": "header",
        "seed": seed,
        "config": cfg.to_dict(),
        "policies": [p.name for p in policies],
        "state": game.snapshot(),
    })

    mc = min_action_cost(cfg)
    stats = {k: 0 for k in STAT_KEYS}
    interactions: List[tuple] = []
    asleep: Set[int] = set()

    def can_act(t) -> bool:
        return t.ap >= mc or t.team_left > 0 or t.draw_left > 0

    def sync(pid: int) -> None:
        """Store the policy's friendliness book; hand back the engine's copy (pinned scores applied)."""
        book = getattr(policies[pid], "friendliness", None)
        if book is not None:
            policies[pid].friendliness = dict(game.set_friendliness(pid, book))

    try:
        while not game.over and game.tick < cfg.max_ticks:
            # Nobody awake can act until the next AP grant (or jury session): skip
            # the empty ticks. (Safe: sleepers only wake on events, and events only
            # happen when someone acts, AP is granted, or the jury meets.)
            if all(t.id in asleep or not can_act(t) for t in game.living()):
                nxt = (game.tick // cfg.ap_interval + 1) * cfg.ap_interval
                game.tick = min(nxt, cfg.max_ticks) - 1

            game.tick += 1
            first_event = len(game.events)
            if game.tick % cfg.ap_interval == 0:
                game.grant_ap()
                if cfg.jury:
                    jurors = game.jurors()
                    game.rng.shuffle(jurors)
                    for j in jurors:
                        sync(j)  # e.g. its killer's score was just pinned at 0
                        target = policies[j].vote(game.observation(j))
                        sync(j)
                        if target is not None and game.vote_reason(j, target) is None:
                            game.cast_vote(j, target)
                    game.close_jury()
            _wake(asleep, game.events[first_event:])

            # Every player who can act decides, in random order. Tick actions are
            # requests resolved below; team actions take effect immediately.
            decided_at = len(game.events)
            requests = []
            order = game.living()
            game.rng.shuffle(order)
            for t in order:
                if t.id in asleep or not can_act(t):
                    continue
                a = policies[t.id].act(game.observation(t.id))
                sync(t.id)
                stats["decisions"] += 1
                # Team actions happen immediately and don't use the tick; ask again after each.
                guard = cfg.team_actions_per_day + 1
                while is_team_action(a) and guard > 0:
                    guard -= 1
                    reason = game.validate(t.id, a)
                    if reason is not None:
                        game.emit({"type": "rejected", "player": t.id, "action": a.to_dict(), "reason": reason}, [t.id])
                        stats["rejected"] += 1
                        a = None
                        break
                    game.apply(t.id, a)
                    stats["team_actions"] += 1
                    a = policies[t.id].act(game.observation(t.id))
                    sync(t.id)
                    stats["decisions"] += 1
                if is_team_action(a):
                    a = None
                if a is None or a is WAIT:
                    if a is WAIT or t.ap < mc:
                        asleep.add(t.id)
                    continue
                reason = game.validate(t.id, a)
                if reason is not None:
                    game.emit({"type": "rejected", "player": t.id, "action": a.to_dict(), "reason": reason}, [t.id])
                    stats["rejected"] += 1
                    if t.ap < mc:
                        asleep.add(t.id)
                else:
                    requests.append((t.id, a))

            # Only one action per tick. Ties are broken at random. Losers are told
            # their action didn't happen, but not why or what happened instead.
            if requests:
                pid, a = requests[game.rng.randrange(len(requests))]
                if len(requests) > 1:
                    dropped = [(q, b) for q, b in requests if q != pid]
                    game.emit({
                        "type": "contention",
                        "winner": pid,
                        "dropped": [{"player": q, "action": b.to_dict()} for q, b in dropped],
                    }, [])
                    for q, b in dropped:
                        game.emit({"type": "dropped", "player": q, "action": b.to_dict()}, [q], view_only=True)
                    stats["contended_ticks"] += 1
                game.apply(pid, a)
                stats["actions"] += 1

            events = game.events[first_event:]
            _wake(asleep, game.events[decided_at:])  # only what happened after they chose to wait
            _count(stats, events, interactions)
            if events:
                log.write({"type": "tick", "tick": game.tick, "events": events, "state": game.snapshot()})

        res = outcome(game)
        result = GameResult(
            seed=seed,
            outcome=res,
            winner=game.winner if res == "win" else None,
            survivors=[t.id for t in game.living()],
            points=score(cfg, game),
            ticks=game.tick,
            placements=game.placements(),
            stats=stats,
            teams={str(k): v for k, v in game.teams.items()},
            priority=[list(p) for p in game.priority],
            friendliness=game.snapshot()["friendliness"],
            interactions=interactions,
        )
        log.write({
            "type": "end",
            "tick": game.tick,
            "outcome": res,
            "reason": {"win": "last tank standing", "draw": "draw agreed", "timeout": "max_ticks"}[res],
            "winner": result.winner,
            "survivors": result.survivors,
            "points": result.points,
            "placements": result.placements,
            "stats": stats,
            "teams": result.teams,
            "priority": result.priority,
            "claims": [sorted(c) for c in game.claims],
            "friendliness": result.friendliness,
        })
        return result
    finally:
        log.close()
