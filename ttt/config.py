"""Game configuration. Every rule that the sources disagree on is a field here."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class GameConfig:
    # Board / setup
    board_size: int = 15
    num_players: int = 10
    starting_hearts: int = 3
    starting_ap: int = 1
    starting_range: int = 2

    # Time: one tick = one unit of game time; at most ONE player action per tick
    # (team actions excepted, see below). A "day" is ap_interval ticks.
    ap_interval: int = 100          # day length: at the start of every day, each living player gets AP
    ap_per_grant: int = 1
    max_ticks: int = 200_000        # safety cap; game ends with no winner if hit

    # Action costs
    move_cost: int = 1
    shoot_cost: int = 1
    shoot_damage: int = 1
    upgrade_range_cost: int = 3
    add_heart_cost: int = 3
    # Giving AP costs exactly the AP given (no extra fee).

    # Caps (None = uncapped)
    max_hearts: Optional[int] = None
    max_range: Optional[int] = 4

    # Geometry
    diagonal_moves: bool = True     # move to any of the 8 neighbours
    range_metric: str = "chebyshev"  # "chebyshev" (square) or "manhattan" (diamond)

    # Death: destroyed tanks are removed from play.
    killer_takes_ap: bool = False   # False: the victim's unspent AP is simply lost

    # Information. Always public: every living tank's position (hence all
    # movement) and kills (who killed whom). Always private: everyone's hearts,
    # AP, range, and every non-move action.
    reveal_shooter_to_victim: bool = False  # victim learns it was hit, not by whom
    reveal_gift_sender: bool = True         # recipient learns who sent them AP

    # Scoring (see ttt/scoring.py). Win = 1 point. A draw needs every living tank
    # to offer it; the n survivors split draw_points (each gets draw_points / n).
    # Timeout = 0 for everyone.
    draw_points: float = 0.5
    draw_max_alive: Optional[int] = 5       # a draw can only be offered with this many tanks or fewer left (None: any)

    # Team actions (invite, accept, leave, set main team, announce, denounce) cost
    # 0 AP and do NOT use the tick's one action: they take effect immediately,
    # whenever the player wants, up to this many per player per day.
    team_actions_per_day: int = 5
    # Offering / withdrawing a draw costs 0 AP but does use the tick's action;
    # capped per day so it can't be toggled endlessly.
    draw_actions_per_day: int = 2

    # Jury: at the start of every day each destroyed player casts ONE vote for a
    # living tank; every tank with at least jury_threshold votes gets jury_award AP.
    jury: bool = True
    jury_threshold: int = 3
    jury_award: int = 1

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "GameConfig":
        return GameConfig(**d)
