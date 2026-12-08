"""Points: what every player is trying to maximise.

    win       1 point to the last tank standing
    draw      the n survivors split 0.5 points (cfg.draw_points): 0.5/n each. Every one of
              them must offer it, and only 5 or fewer tanks may be left (cfg.draw_max_alive)
    timeout   0 for everyone (max_ticks reached with no result)

The draw is the collaboration incentive. A small group of survivors can stop
fighting and split half a point, so it can pay to keep someone alive rather than
kill them. A win is still worth twice the whole draw pot, so the pull to betray
stays strong.
"""
from __future__ import annotations

from typing import List

from .config import GameConfig


def outcome(game) -> str:
    if len(game.living()) == 1:
        return "win"
    if game.draw_agreed:
        return "draw"
    return "timeout"


def score(cfg: GameConfig, game) -> List[float]:
    pts = [0.0] * cfg.num_players
    alive = [t.id for t in game.living()]
    res = outcome(game)
    if res == "win":
        pts[alive[0]] = 1.0
    elif res == "draw":
        for i in alive:
            pts[i] = cfg.draw_points / len(alive)
    return pts
