"""Run one or more games from the command line.

    python3 -m ttt.run --seed 1
    python3 -m ttt.run --policies sniper/0.9,sniper/0.1,aggressive/0.5,random --games 100
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

from .config import GameConfig
from .policies import STYLES, make_policy
from .runner import run_game

# play style / loyalty (0 = backstabber .. 1 = loyal)
DEFAULT_POLICIES = ("aggressive/0.9,aggressive/0.1,aggressive/0.6,aggressive/0.3,"
                    "sniper/0.8,sniper/0.2,sniper/0.5,random/1,random/0,random/0.7")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Tank Turn Tactics games.")
    ap.add_argument("--policies", default=DEFAULT_POLICIES,
                    help="comma-separated, one per player: style/loyalty with style in {%s} and loyalty "
                         "0..1 (or loyal, traitor, solo), or rl:<checkpoint.pt>" % ",".join(STYLES))
    ap.add_argument("--seed", type=int, default=0, help="seed of the first game")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--logdir", default="logs", help="where to write logs ('' to disable)")
    ap.add_argument("--board", type=int, default=15)
    ap.add_argument("--ap-interval", type=int, default=100)
    args = ap.parse_args()

    names = [s.strip() for s in args.policies.split(",")]
    cfg = GameConfig(board_size=args.board, num_players=len(names), ap_interval=args.ap_interval)
    if args.logdir:
        os.makedirs(args.logdir, exist_ok=True)

    points: Counter = Counter()
    outcomes: Counter = Counter()
    for g in range(args.games):
        seed = args.seed + g
        path = os.path.join(args.logdir, "game_seed%d.jsonl" % seed) if args.logdir else None
        res = run_game(cfg, [make_policy(n) for n in names], seed=seed, log_path=path)
        outcomes[res.outcome] += 1
        for pid, p in enumerate(res.points):
            points[names[pid]] += p
        if args.games <= 10:
            if res.outcome == "win":
                label = "P%d (%s) wins" % (res.winner, names[res.winner])
            elif res.outcome == "draw":
                label = "draw between %s" % res.survivors
            else:
                label = "timeout, no result"
            print("seed %d: %s at tick %d, points %s, %s%s"
                  % (seed, label, res.ticks, [round(p, 3) for p in res.points], res.stats,
                     ("  -> " + path) if path else ""))
    if args.games > 1:
        print("\nOver %d games: %s" % (args.games, dict(outcomes)))
        print("Average points per seat, by policy:")
        for name in sorted(set(names), key=lambda n: -points[n] / names.count(n)):
            print("  %-28s %.3f  (seats: %d)" % (name, points[name] / names.count(name) / args.games, names.count(name)))
        def loyalty_band(n):
            t = (n.split("/") + ["solo"])[1]
            if t == "solo":
                return "solo"
            v = {"loyal": 0.9, "traitor": 0.1}.get(t) or float(t)
            return "low (0-0.3)" if v < 0.35 else "mid (0.4-0.6)" if v < 0.65 else "high (0.7-1)"

        for label, key in (("play style", lambda n: n.split("/")[0]), ("loyalty", loyalty_band)):
            groups = {}
            for n in names:
                if not n.startswith("rl:"):
                    groups.setdefault(key(n), []).append(n)
            if len(groups) > 1:
                print("Average points per seat, by %s:" % label)
                for k, ns in sorted(groups.items(), key=lambda kv: -sum(points[n] for n in set(kv[1])) / len(kv[1])):
                    print("  %-28s %.3f  (seats: %d)" % (k, sum(points[n] for n in set(ns)) / len(ns) / args.games, len(ns)))


if __name__ == "__main__":
    main()
