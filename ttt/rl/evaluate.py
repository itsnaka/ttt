"""Evaluate agents (or bots) in the evaluation lineups with many games.

    python3 -m ttt.rl.evaluate runs/r2/best.pt runs/r2/latest.pt sniper/0.5 --games 200

Each entry plays --games games in each lineup (vs_mix, vs_loyal, vs_traitor), in
one seat rotated across games; the other 9 seats are the lineup's bots. Every
entry plays the same seeds and seats, so the numbers compare directly. Prints
points per game with a 95% interval, and outright wins.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp

from ..config import GameConfig
from ..policies import make_policy
from ..runner import run_game
from .train import EVAL_LINEUPS


def _play(job):
    import torch
    torch.set_num_threads(1)
    from .agent import RLPolicy
    entry, lineup, g, max_ticks = job
    cfg = GameConfig(max_ticks=max_ticks)
    others = list(EVAL_LINEUPS[lineup])
    seat = g % cfg.num_players
    me = RLPolicy.from_path(entry, name="rl") if entry.endswith(".pt") else make_policy(entry)
    pols = [make_policy(s) for s in others[:seat]] + [me] + [make_policy(s) for s in others[seat:]]
    res = run_game(cfg, pols, seed=2 * 10 ** 6 + g)
    return entry, lineup, res.points[seat]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate checkpoints or bots in the evaluation lineups.")
    ap.add_argument("entries", nargs="+", help="checkpoint .pt files or bot names like sniper/0.5")
    ap.add_argument("--games", type=int, default=200, help="games per lineup")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-ticks", type=int, default=20_000)
    args = ap.parse_args()
    jobs = [(e, l, g, args.max_ticks) for e in args.entries for l in EVAL_LINEUPS for g in range(args.games)]
    pts = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for e, l, p in pool.imap_unordered(_play, jobs, chunksize=4):
            pts.setdefault((e, l), []).append(p)

    def stat(xs):
        n = len(xs)
        m = sum(xs) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1))
        return m, 1.96 * sd / math.sqrt(n), sum(x == 1.0 for x in xs)

    lineups = list(EVAL_LINEUPS)
    print("%d games per lineup; points per game ± 95%% interval (outright wins)" % args.games)
    print("%-28s" % "" + "".join("%-24s" % l for l in lineups) + "all")
    for e in args.entries:
        cells, allp = [], []
        for l in lineups:
            xs = pts[(e, l)]
            allp += xs
            m, ci, w = stat(xs)
            cells.append("%.3f ± %.3f (%d)" % (m, ci, w))
        m, ci, w = stat(allp)
        print("%-28s" % e[-28:] + "".join("%-24s" % c for c in cells) + "%.3f ± %.3f (%d)" % (m, ci, w))


if __name__ == "__main__":
    main()
