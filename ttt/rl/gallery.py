"""Play a few logged games with every saved checkpoint of a run, so you can watch
how the agent's play changes over training.

    python3 -m ttt.rl.gallery runs/mac1                # games for every iter_XXXX.pt not done yet
    python3 -m ttt.rl.gallery runs/mac1 --workers 6

For each checkpoint it plays one game of each kind and logs it to
runs/<run>/games/iter_XXXX_<kind>.jsonl:
    selfplay     all 10 seats are the agent
    vs_mix       the agent in one seat, the evaluation bots with loyalty 0 ... 1
    vs_loyal     ... with loyal bots (0.9)
    vs_traitor   ... with traitor bots (0.1)
The agent's seat rotates from checkpoint to checkpoint. Games already logged are
skipped, so it is cheap to run again as training saves more checkpoints.
`python3 -m ttt.progress runs/<run>` then lists them in the game catalog.
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import re

from ..config import GameConfig
from ..policies import make_policy
from ..runner import run_game
from .train import EVAL_LINEUPS

KINDS = ["selfplay", "vs_mix", "vs_loyal", "vs_traitor"]


def seats_for(kind: str, it: int, n: int) -> list:
    if kind == "selfplay":
        return ["rl"] * n
    others = list(EVAL_LINEUPS[kind])
    seat = (it // 10) % n
    return others[:seat] + ["rl"] + others[seat:]


def _play(job) -> str:
    import torch
    torch.set_num_threads(1)
    from .agent import RLPolicy
    ckpt, kind, it, out, max_ticks = job
    cfg = GameConfig(max_ticks=max_ticks)
    pols = [RLPolicy.from_path(ckpt, name="rl") if s == "rl" else make_policy(s)
            for s in seats_for(kind, it, cfg.num_players)]
    tmp = out + ".part"
    run_game(cfg, pols, seed=it * 10 + KINDS.index(kind), log_path=tmp)
    os.replace(tmp, out)  # only finished games appear
    return out


def jobs_for(run_dir: str, kinds=KINDS, max_ticks: int = 20_000) -> list:
    out_dir = os.path.join(run_dir, "games")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for ckpt in sorted(glob.glob(os.path.join(run_dir, "iter_*.pt"))):
        it = int(re.search(r"iter_(\d+)\.pt", ckpt).group(1))
        for kind in kinds:
            out = os.path.join(out_dir, "iter_%04d_%s.jsonl" % (it, kind))
            if not os.path.exists(out):
                jobs.append((ckpt, kind, it, out, max_ticks))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description="Log sample games for each checkpoint of a run.")
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kinds", default=",".join(KINDS), help="comma-separated: " + ",".join(KINDS))
    ap.add_argument("--max-ticks", type=int, default=20_000)
    args = ap.parse_args()
    kinds = [k for k in args.kinds.split(",") if k]
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        ap.error("unknown kinds: %s" % ", ".join(bad))
    jobs = jobs_for(args.run_dir, kinds, args.max_ticks)
    if not jobs:
        print("all games already logged")
        return
    print("playing %d games on %d workers..." % (len(jobs), args.workers))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(_play, jobs), 1):
            print("  [%d/%d] %s" % (i, len(jobs), os.path.basename(out)))


if __name__ == "__main__":
    main()
