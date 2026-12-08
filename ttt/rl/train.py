"""PPO self-play training.

    python3 -m ttt.rl.train --run first --iters 200
    python3 -m ttt.rl.train --run first --iters 400 --resume      # keep going

Each iteration plays a batch of games ("tables") in parallel worker processes:
  * selfplay (--selfplay-frac): all 10 seats are the current agent;
  * loyal (--loyal-frac): 1-2 copies of the current agent among scripted bots
    with loyalty 0.8-1.0, so it learns to play with and against groups that keep
    their word;
  * mixed (the rest): 1-3 copies of the current agent among opponents drawn from
    scripted bots and frozen snapshots of earlier versions of the agent (the
    league, --pool-size of them, spread over its history).
Each scripted bot gets a play style (sniper/aggressive/random/idle) and, except
at loyal tables, a loyalty from 0 (backstabber) to 1 (loyal) drawn uniformly.
Every seat played by the current agent contributes its decisions to training
(parameter sharing), so a self-play game gives 10 seats of data and the others
1-3: metrics.csv records each kind's share of the trained decisions. The reward is the player's points at the end of the game:
1 for a win, 0.5/n for an n-way draw, 0 otherwise.

Training-only teammate bonus (--team-bonus, default 0.3): early on, each agent
also gets team_bonus x the average points of the other members of its main team
(as the game ended), so that cooperation gets discovered at all. It fades
linearly to 0 by iteration --team-bonus-iters; after that, as in evaluation, an
agent is scored on its own points only. Set --team-bonus 0 to turn it off.

The network also has a friendliness head (its own 0-10 book on every other
tank), trained with a prediction loss (--friend-coef) to anticipate how each
tank will really treat it for the rest of the game.

Choosing best.pt: every --eval-every iterations a quick evaluation (--eval-games
per lineup) runs. When its average over the three lineups is among the
--confirm-top best quick averages so far, a large one confirms it: --confirm-games
per lineup, on the same games and seats as python3 -m ttt.rl.evaluate. best.pt is
the checkpoint with the best confirmed average over all three lineups.

Start from another run's checkpoint with --init runs/r2/iter_0250.pt: the new
run continues its iteration count (so a faded team bonus stays off), fills the
league from that run's saved checkpoints, and confirms the starting point first.

The network is recurrent, so PPO trains on chunks of --seq-len consecutive
decisions, starting from the memory state the agent had when it played them.

Outputs in runs/<run>/: latest.pt, best.pt, iter_XXXX.pt, metrics.csv, and a
sample game log per evaluation (view with python3 -m ttt.viz).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import glob
import re

import numpy as np
import torch
import torch.nn.functional as F

from ..config import GameConfig
from ..policies import make_policy
from ..runner import run_game
from .agent import RLPolicy
from .features import action_dim
from .model import PolicyNet, load, save

# Scripted bots are "play style/loyalty"; the two are drawn independently.
_STYLES = ["sniper", "aggressive", "random", "aggressive", "sniper", "aggressive", "random", "aggressive", "sniper"]
EVAL_LINEUPS = {
    # the agent takes one seat (rotated across games); the rest are these bots
    "vs_mix": ["%s/%g" % (s, i / 8) for i, s in enumerate(_STYLES)],   # loyalty 0, 0.125, ..., 1
    "vs_loyal": [s + "/0.9" for s in _STYLES],
    "vs_traitor": [s + "/0.1" for s in _STYLES],
}
BASELINE_BOT = "sniper/0.5"   # plays the agent's seat once, as the reference to beat
STYLE_WEIGHTS = {"sniper": 35, "aggressive": 35, "random": 20, "idle": 10}
COOP_STATS = ("team_actions", "joins", "announces", "ap_to_teammates", "betrayal_shots", "betrayal_kills",
              "jury_awards")


def random_bot(rng: random.Random, loyalties=tuple(range(11))) -> str:
    """A scripted bot: a weighted play style, and a loyalty (in tenths) drawn from `loyalties`."""
    pick = lambda w: rng.choices(list(w), weights=list(w.values()))[0]
    return "%s/%g" % (pick(STYLE_WEIGHTS), rng.choice(loyalties) / 10)   # default: uniform on 0, 0.1, ..., 1


LOYAL_TENTHS = (8, 9, 10)
TABLES = ("selfplay", "loyal", "mixed")
CONFIRM_SEED = 2 * 10 ** 6   # same seeds as ttt.rl.evaluate


@dataclass
class TrainConfig:
    run: str = "default"
    iters: int = 200
    games_per_iter: int = 56
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 2048
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    selfplay_frac: float = 0.15       # share of games where all seats are the current agent
    loyal_frac: float = 0.35          # share of games at a loyal table (bots with loyalty 0.8-1.0)
    snapshot_every: int = 10          # iterations between frozen copies added to the league
    pool_size: int = 12               # frozen copies kept: the newest half, the rest spread over history
    eval_every: int = 10
    eval_games: int = 60              # per lineup, quick evaluation
    confirm_games: int = 200          # per lineup, large evaluation that picks best.pt (0 = pick by quick eval)
    confirm_top: int = 3              # confirm a quick eval that ranks among this many best so far
    init: str = ""                    # start from this checkpoint (e.g. runs/r2/iter_0250.pt)
    max_ticks: int = 20_000           # timeout = 0 points for everyone
    seed: int = 0
    hidden: int = 48
    blocks: int = 3
    memory: int = 128                 # size of the recurrent (GRU) state
    seq_len: int = 16                 # decisions per training chunk (backprop through time)
    team_bonus: float = 0.3           # training-only bonus for main-team mates' points ...
    team_bonus_iters: int = 150       # ... fading linearly to 0 at this iteration
    friend_coef: float = 0.5          # weight of the friendliness-prediction loss
    device: str = "auto"              # where PPO updates run: auto | cpu | mps | cuda


# --------------------------------------------------------------------------- workers

_W: Dict[str, object] = {}


def _init_worker():
    torch.set_num_threads(1)


def _model_from(key, spec, state):
    """Cache models inside a worker so each version is only rebuilt once."""
    if _W.get(key) is None:
        m = PolicyNet(**spec)
        m.load_state_dict(state)
        m.eval()
        # keep the cache small: drop the previous learner version
        for k in [k for k in _W if k[0] == key[0] and k != key and key[0] == "learner"]:
            del _W[k]
        _W[key] = m
    return _W[key]


def play(task: dict) -> dict:
    """Play one game. Returns recorded trajectories of the current agent's seats."""
    cfg = GameConfig(**task["cfg"])
    learner = _model_from(("learner", task["version"]), task["spec"], task["learner"])
    pols = []
    for spec in task["seats"]:
        kind, arg = spec
        if kind == "learner":
            pols.append(RLPolicy(learner, name="rl", record=task["record"]))
        elif kind == "snap":
            m = _model_from(("snap", arg), task["spec"], task["snaps"][arg])
            pols.append(RLPolicy(m, name="snap%d" % arg))
        else:
            pols.append(make_policy(arg))
    res = run_game(cfg, pols, seed=task["seed"], log_path=task.get("log_path"))
    trajs = []
    for seat, (spec, p) in enumerate(zip(task["seats"], pols)):
        if spec[0] == "learner" and task["record"] and p.steps:
            trajs.append({
                "planes": np.stack([s["planes"] for s in p.steps]),
                "scalars": np.stack([s["scalars"] for s in p.steps]),
                "mask": np.packbits(np.stack([s["mask"] for s in p.steps]), axis=1),  # 8x smaller
                "action": np.array([s["action"] for s in p.steps], dtype=np.int64),
                "logp": np.array([s["logp"] for s in p.steps], dtype=np.float32),
                "value": np.array([s["value"] for s in p.steps], dtype=np.float32),
                "h": np.stack([s["h"] for s in p.steps]),
                **friend_targets(np.array([s["tick"] for s in p.steps]), np.stack([s["cells"] for s in p.steps]),
                                 seat, res.interactions, cfg.board_size * cfg.board_size),
                "points": res.points[seat],
                "reward": res.points[seat] + task.get("team_bonus", 0.0) * team_share(res, seat),
            })
    return {
        "trajs": trajs,
        "points": res.points,
        "seats": task["seats"],
        "outcome": res.outcome,
        "ticks": res.ticks,
        "stats": res.stats,
        "tag": task.get("tag"),
        "table": task.get("table"),
    }


def friend_targets(ticks: np.ndarray, cells: np.ndarray, me: int, interactions, n_cells: int) -> dict:
    """What the friendliness head learns to predict: how each other tank actually
    treats me from this decision on. 0..1 (x10 = score): 0 if it kills me, else
    0.5 + 0.5 * tanh((AP it gives me - hits it lands on me) / 2)."""
    T, P = cells.shape
    tgt = np.full((T, P), 0.5, dtype=np.float32)
    for b in range(P):
        hits = np.array(sorted(t for t, a, v, k, _ in interactions if a == b and v == me and k == "hit"))
        gifts = sorted((t, amt) for t, a, v, k, amt in interactions if a == b and v == me and k == "gift")
        kill = [t for t, a, v, k, _ in interactions if a == b and v == me and k == "kill"]
        n_hits = len(hits) - np.searchsorted(hits, ticks, "left") if len(hits) else np.zeros(T)
        if gifts:
            gt = np.array([g[0] for g in gifts])
            suffix = np.concatenate([np.cumsum([g[1] for g in gifts][::-1])[::-1], [0]])
            n_gifts = suffix[np.searchsorted(gt, ticks, "left")]
        else:
            n_gifts = np.zeros(T)
        tgt[:, b] = 0.5 + 0.5 * np.tanh((n_gifts - n_hits) / 2.0)
        if kill:
            tgt[ticks <= kill[0], b] = 0.0
    fmap = np.zeros((T, n_cells), dtype=np.float16)
    fmask = np.zeros((T, n_cells), dtype=bool)
    rows, cols = np.nonzero(cells >= 0)
    fmap[rows, cells[rows, cols]] = tgt[rows, cols]
    fmask[rows, cells[rows, cols]] = True
    return {"ftgt": fmap, "fmask": fmask}


def team_share(res, seat: int) -> float:
    """Average points of the other members of `seat`'s main team when the game ended."""
    if not res.priority[seat]:
        return 0.0
    mates = [m for m in res.teams[str(res.priority[seat][0])] if m != seat]
    return float(np.mean([res.points[m] for m in mates])) if mates else 0.0


# --------------------------------------------------------------------------- lineups

def training_lineup(rng: random.Random, tc: TrainConfig, snaps: List[int], n: int) -> Tuple[str, list]:
    """Returns (table kind, seats)."""
    u = rng.random()
    if u < tc.selfplay_frac:
        return "selfplay", [("learner", None)] * n
    if u < tc.selfplay_frac + tc.loyal_frac:
        k = rng.randint(1, min(2, n - 1))
        seats = [("learner", None)] * k + [("scripted", random_bot(rng, LOYAL_TENTHS)) for _ in range(n - k)]
        rng.shuffle(seats)
        return "loyal", seats
    k = rng.randint(1, min(3, n - 1))
    seats = [("learner", None)] * k
    for _ in range(n - k):
        if snaps and rng.random() < 0.5:
            seats.append(("snap", rng.choice(snaps)))
        else:
            seats.append(("scripted", random_bot(rng)))
    rng.shuffle(seats)
    return "mixed", seats


def trim_league(snaps: dict, size: int) -> None:
    """Keep at most `size` snapshots: the newest half always; among the older ones,
    drop the one closest to its neighbours, so they stay spread over the whole history."""
    while len(snaps) > size:
        keys = sorted(snaps)
        n_old = len(keys) - max(1, size // 2)
        gap = lambda i: keys[i + 1] - keys[i - 1] if i > 0 else 2 * (keys[1] - keys[0])
        del snaps[keys[min(range(n_old), key=lambda i: (gap(i), -i))]]   # ties: drop the newer


def league_from_disk(sources: List[Tuple[str, int]], size: int) -> Dict[int, dict]:
    """Seed the league from saved iter_XXXX.pt checkpoints. `sources` are (run dir,
    last iteration to take from it); earlier sources win on equal iterations. Keeps
    the newest, and the rest evenly spaced back to the start."""
    found = {}
    for d, up_to in sources:
        for path in glob.glob(os.path.join(d, "iter_*.pt")):
            it = int(re.search(r"iter_(\d+)\.pt$", path).group(1))
            if it <= up_to and it not in found:
                found[it] = path
    its = sorted(found)
    if len(its) > size:
        its = sorted({its[round(i * (len(its) - 1) / (size - 1))] for i in range(size)}) if size > 1 else its[-1:]
    out = {}
    for it in its:
        ck = torch.load(found[it], map_location="cpu", weights_only=False)
        out[it] = ck["state_dict"]
    return out


def eval_lineup(name: str, game_idx: int, agent=("learner", None)) -> list:
    others = [("scripted", b) for b in EVAL_LINEUPS[name]]
    seat = game_idx % (len(others) + 1)
    return others[:seat] + [agent] + others[seat:]


# --------------------------------------------------------------------------- PPO

def gae(values: np.ndarray, reward: float, gamma: float, lam: float):
    T = len(values)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nv = values[t + 1] if t + 1 < T else 0.0
        r = reward if t == T - 1 else 0.0
        delta = r + gamma * nv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def ppo_update(model, opt, trajs, tc: TrainConfig, device: torch.device) -> dict:
    """PPO on chunks of tc.seq_len consecutive decisions from one player's game.
    Each chunk starts from the recurrent state recorded when it was played."""
    L = tc.seq_len
    for t in trajs:
        t["adv"], t["ret"] = gae(t["value"], t["reward"], tc.gamma, tc.lam)
    all_adv = np.concatenate([t["adv"] for t in trajs])
    mu, sd = float(all_adv.mean()), float(all_adv.std()) + 1e-8
    chunks = [(ti, s0) for ti, t in enumerate(trajs) for s0 in range(0, len(t["action"]), L)]
    per_mb = max(1, tc.minibatch // L)
    A = action_dim(GameConfig(board_size=model.board_size))

    def batch(ids):
        B = len(ids)
        t0 = trajs[0]
        planes = np.zeros((B, L) + t0["planes"].shape[1:], dtype=np.float32)
        scalars = np.zeros((B, L, t0["scalars"].shape[1]), dtype=np.float32)
        mask = np.zeros((B, L, A), dtype=bool)
        mask[:, :, 0] = True  # padding steps: any legal action, ignored by the loss
        actions = np.zeros((B, L), dtype=np.int64)
        old = np.zeros((B, L), dtype=np.float32)
        adv = np.zeros((B, L), dtype=np.float32)
        ret = np.zeros((B, L), dtype=np.float32)
        valid = np.zeros((B, L), dtype=bool)
        h0 = np.zeros((B, t0["h"].shape[1]), dtype=np.float32)
        ftgt = np.zeros((B, L, t0["ftgt"].shape[1]), dtype=np.float32)
        fmask = np.zeros((B, L, t0["ftgt"].shape[1]), dtype=bool)
        for b, (ti, s0) in enumerate(ids):
            t = trajs[ti]
            k = min(L, len(t["action"]) - s0)
            sl = slice(s0, s0 + k)
            planes[b, :k] = t["planes"][sl]
            scalars[b, :k] = t["scalars"][sl]
            mask[b, :k] = np.unpackbits(t["mask"][sl], axis=1, count=A).astype(bool)
            actions[b, :k] = t["action"][sl]
            old[b, :k] = t["logp"][sl]
            adv[b, :k] = (t["adv"][sl] - mu) / sd
            ret[b, :k] = t["ret"][sl]
            valid[b, :k] = True
            h0[b] = t["h"][s0]
            ftgt[b, :k] = t["ftgt"][sl]
            fmask[b, :k] = t["fmask"][sl]
        to = lambda a: torch.from_numpy(a).to(device)
        return [to(a) for a in (planes, scalars, mask, actions, old, adv, ret, valid, h0, ftgt, fmask)]

    stats = {"pg_loss": 0.0, "v_loss": 0.0, "f_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
    n = 0
    model.train()
    for _ in range(tc.epochs):
        order = np.random.permutation(len(chunks))
        for i in range(0, len(chunks), per_mb):
            planes, scalars, mask, actions, old, adv, ret, valid, h0, ftgt, fmask = batch(
                [chunks[j] for j in order[i:i + per_mb]])
            logits, v, _, friend = model(planes, scalars, mask, h0)
            logp_all = F.log_softmax(logits, -1)
            logp = logp_all.gather(2, actions[..., None]).squeeze(2)
            ratio = torch.exp(logp - old)
            w = valid.float()
            cnt = w.sum()
            pg = -(torch.min(ratio * adv, torch.clamp(ratio, 1 - tc.clip, 1 + tc.clip) * adv) * w).sum() / cnt
            vl = 0.5 * ((v - ret).pow(2) * w).sum() / cnt
            ent = (-(logp_all.exp() * logp_all.masked_fill(~mask, 0.0)).sum(-1) * w).sum() / cnt
            fm = fmask.float()
            fl = ((friend - ftgt).pow(2) * fm).sum() / fm.sum().clamp(min=1.0)
            loss = pg + tc.vf_coef * vl - tc.ent_coef * ent + tc.friend_coef * fl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.max_grad_norm)
            opt.step()
            with torch.no_grad():
                stats["pg_loss"] += pg.item()
                stats["v_loss"] += vl.item()
                stats["f_loss"] += fl.item()
                stats["entropy"] += ent.item()
                stats["approx_kl"] += (((old - logp) * w).sum() / cnt).item()
                stats["clipfrac"] += ((((ratio - 1).abs() > tc.clip).float() * w).sum() / cnt).item()
            n += 1
    model.eval()
    out = {k: v / max(1, n) for k, v in stats.items()}
    out["steps"] = len(all_adv)
    return out


# --------------------------------------------------------------------------- main loop

def main() -> None:
    ap = argparse.ArgumentParser(description="Train a Tank Turn Tactics agent with PPO self-play.")
    for f in dataclasses.fields(TrainConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    ap.add_argument("--resume", action="store_true", help="continue from runs/<run>/latest.pt")
    args = ap.parse_args()
    tc = TrainConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig)})

    run_dir = os.path.join("runs", tc.run)
    os.makedirs(run_dir, exist_ok=True)
    cfg = GameConfig(max_ticks=tc.max_ticks)
    torch.manual_seed(tc.seed)
    rng = random.Random(tc.seed)

    start_iter, best = 0, -1.0
    quick_hist: List[float] = []      # quick-eval averages so far, to decide what to confirm
    ck: dict = {}
    resumed = args.resume and os.path.exists(os.path.join(run_dir, "latest.pt"))
    if resumed:
        ck = torch.load(os.path.join(run_dir, "latest.pt"), map_location="cpu", weights_only=False)
        model = PolicyNet(**ck["spec"])
        model.load_state_dict(ck["state_dict"])
        start_iter, best = ck.get("iter", 0), ck.get("best", -1.0)
        quick_hist = list(ck.get("quick_hist", []))
        print("resumed from iter", start_iter)
    elif tc.init:
        ini = torch.load(tc.init, map_location="cpu", weights_only=False)
        model = PolicyNet(**ini["spec"])
        model.load_state_dict(ini["state_dict"])
        start_iter = ini.get("iter", 0)
        print("starting from %s (iter %d)" % (tc.init, start_iter))
    else:
        model = PolicyNet(board_size=cfg.board_size, hidden=tc.hidden, blocks=tc.blocks, memory=tc.memory)
    init_path = ck.get("init") or (tc.init if not resumed else "")
    init_iter = ck.get("init_iter", start_iter if init_path and not resumed else 0)
    sources = [(run_dir, start_iter)] + ([(os.path.dirname(init_path), init_iter)] if init_path else [])
    snaps: Dict[int, dict] = league_from_disk(sources, tc.pool_size)
    if snaps:
        print("league:", ", ".join("iter %d" % k for k in sorted(snaps)))
    device = pick_device(tc.device)
    model.to(device).eval()
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr)
    if args.resume and "opt" in ck:
        opt.load_state_dict(ck["opt"])
    print("PPO updates on", device, "| rollouts on", tc.workers, "CPU workers")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"train": dataclasses.asdict(tc), "game": cfg.to_dict()}, f, indent=2)

    metrics_path = os.path.join(run_dir, "metrics.csv")
    new_file = not os.path.exists(metrics_path) or not args.resume
    mfile = open(metrics_path, "w" if new_file else "a", newline="")
    writer = None

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(tc.workers, initializer=_init_worker)
    cfg_d = cfg.to_dict()
    spec = model.spec()

    def task(seats, seed, record, tag=None, log_path=None, team_bonus=0.0, table=None):
        return {"cfg": cfg_d, "spec": spec, "version": version, "learner": state, "seats": seats,
                "snaps": {k: snaps[k] for kind, k in seats if kind == "snap"},
                "seed": seed, "record": record, "tag": tag, "log_path": log_path, "team_bonus": team_bonus,
                "table": table}

    def evaluate(games: int, seed0: int) -> dict:
        """The current model (`state`) in one seat of each lineup; the seat rotates g % n."""
        out = {}
        for name in EVAL_LINEUPS:
            ts = [task(eval_lineup(name, g), seed0 + g, False, tag=g % cfg.num_players) for g in range(games)]
            pts = [r["points"][r["tag"]] for r in pool.map(play, ts)]
            out[name] = (float(np.mean(pts)), sum(p == 1.0 for p in pts))
        return out

    def confirm(it: int) -> Tuple[float, dict]:
        t = time.time()
        c = evaluate(tc.confirm_games, CONFIRM_SEED)
        avg = float(np.mean([v[0] for v in c.values()]))
        print("  confirm @%d (%d games per lineup): %s | all %.3f%s  [%.0fs]" % (
            it, tc.confirm_games, ", ".join("%s %.3f" % (k, v[0]) for k, v in c.items()), avg,
            " | best so far %.3f" % best if best >= 0 else "", time.time() - t))
        return avg, c

    assert all(len(b) == cfg.num_players - 1 for b in EVAL_LINEUPS.values()), "EVAL_LINEUPS must fill the other seats"
    # Reference: how well a sniper does in the evaluation seat.
    print("measuring the %s baseline in the evaluation lineups..." % BASELINE_BOT)
    version, state = -1, cpu_state(model)
    baseline = {}
    for name in EVAL_LINEUPS:
        tasks = [task(eval_lineup(name, g, ("scripted", BASELINE_BOT)), 10 ** 6 + g, False, tag=g % cfg.num_players)
                 for g in range(tc.eval_games)]
        res = pool.map(play, tasks)
        baseline[name] = float(np.mean([r["points"][r["tag"]] for r in res]))
    print(BASELINE_BOT, "baseline:", {k: round(v, 3) for k, v in baseline.items()}, "(chance = %.3f)" % (1 / cfg.num_players))
    with open(os.path.join(run_dir, "baseline.json"), "w") as f:  # read by ttt.progress
        json.dump({k: round(v, 4) for k, v in baseline.items()}, f)

    if tc.confirm_games and init_path and not resumed:
        # the starting checkpoint is the score to beat
        version, state = start_iter - 0.5, cpu_state(model)
        best, c = confirm(start_iter)
        save(model, os.path.join(run_dir, "best.pt"), iter=start_iter, best=best, init=init_path)
        with open(os.path.join(run_dir, "start.json"), "w") as f:   # read by ttt.progress
            json.dump({"iter": start_iter, "init": init_path, "confirm_all": round(best, 4),
                       **{"confirm_" + k: round(m, 4) for k, (m, w) in c.items()}}, f)
        print("  -> best.pt = the starting checkpoint")

    try:
        for it in range(start_iter + 1, start_iter + tc.iters + 1):
            t0 = time.time()
            version = it
            state = cpu_state(model)
            snap_ids = sorted(snaps)
            bonus = tc.team_bonus * max(0.0, 1.0 - (it - 1) / max(1, tc.team_bonus_iters))
            tasks = []
            for _ in range(tc.games_per_iter):
                table, seats = training_lineup(rng, tc, snap_ids, cfg.num_players)
                tasks.append(task(seats, rng.randrange(2 ** 31), True, team_bonus=bonus, table=table))
            results = pool.map(play, tasks)
            trajs = [t for r in results for t in r["trajs"]]
            n_dec = {k: sum(len(t["action"]) for r in results if r["table"] == k for t in r["trajs"]) for k in TABLES}
            tot_dec = max(1, sum(n_dec.values()))
            t_play = time.time() - t0
            st = ppo_update(model, opt, trajs, tc, device)
            outcomes = {k: sum(r["outcome"] == k for r in results) for k in ("win", "draw", "timeout")}
            # cooperation stats, per game, from pure self-play games (every seat is the agent)
            selfplay = [r for r in results if all(k == "learner" for k, _ in r["seats"])]
            coop = {"sp_" + k: round(float(np.mean([r["stats"][k] for r in selfplay])), 2) if selfplay else ""
                    for k in COOP_STATS}
            row = {
                "iter": it,
                "train_points": float(np.mean([t["points"] for t in trajs])) if trajs else 0.0,
                "team_bonus": round(bonus, 4),
                "games": len(results),
                "wins": outcomes["win"], "draws": outcomes["draw"], "timeouts": outcomes["timeout"],
                "mean_ticks": float(np.mean([r["ticks"] for r in results])),
                **coop,
                **{k: round(v, 5) for k, v in st.items()},
                **{"share_" + k: round(n_dec[k] / tot_dec, 3) for k in TABLES},
                "sec_play": round(t_play, 1), "sec_total": round(time.time() - t0, 1),
            }

            if it % tc.snapshot_every == 0:
                snaps[it] = cpu_state(model)
                trim_league(snaps, tc.pool_size)

            if it % tc.eval_every == 0:
                version = it + 0.5
                state = cpu_state(model)
                for name, (m, w) in evaluate(tc.eval_games, 10 ** 6).items():
                    row["eval_" + name] = round(m, 4)
                    row["eval_%s_wins" % name] = w
                quick = float(np.mean([row["eval_" + k] for k in EVAL_LINEUPS]))
                quick_hist.append(quick)
                sample = os.path.join(run_dir, "sample_iter%04d.jsonl" % it)
                pool.apply(play, (task(eval_lineup("vs_mix", it), it, False, log_path=sample),))
                save(model, os.path.join(run_dir, "iter_%04d.pt" % it), iter=it)
                print("  eval @%d: %s | all %.3f  -> %s" % (it, ", ".join(
                    "%s %.3f (baseline %.3f)" % (k, row["eval_" + k], baseline[k]) for k in EVAL_LINEUPS), quick, sample))
                if tc.confirm_games:
                    if sorted(quick_hist, reverse=True).index(quick) < tc.confirm_top:
                        score, c = confirm(it)
                        row["confirm_all"] = round(score, 4)
                        for k, (m, w) in c.items():
                            row["confirm_" + k] = round(m, 4)
                            row["confirm_%s_wins" % k] = w
                        if score > best:
                            best = score
                            save(model, os.path.join(run_dir, "best.pt"), iter=it, best=best, init=init_path)
                            print("  -> new best.pt")
                elif quick > best:
                    best = quick
                    save(model, os.path.join(run_dir, "best.pt"), iter=it, best=best, init=init_path)
            save(model, os.path.join(run_dir, "latest.pt"), iter=it, best=best, opt=opt.state_dict(),
                 quick_hist=quick_hist, init=init_path, init_iter=init_iter)

            if writer is None:
                evals = [x for k in EVAL_LINEUPS for x in ("eval_" + k, "eval_%s_wins" % k)]
                evals += ["confirm_all"] + [x for k in EVAL_LINEUPS for x in ("confirm_" + k, "confirm_%s_wins" % k)]
                fields = list(row) + [k for k in evals if k not in row]
                writer = csv.DictWriter(mfile, fieldnames=fields)
                if new_file:
                    writer.writeheader()
            writer.writerow(row)
            mfile.flush()
            print("iter %4d | %6d steps | pts %.3f | W/D/T %d/%d/%d | joins %s stabs %s jury %s | ent %.2f kl %.4f | %.0fs"
                  % (it, row["steps"], row["train_points"], row["wins"], row["draws"], row["timeouts"],
                     coop["sp_joins"], coop["sp_betrayal_shots"], coop["sp_jury_awards"],
                     row["entropy"], row["approx_kl"], row["sec_total"]))
    finally:
        pool.close()
        pool.join()
        mfile.close()


if __name__ == "__main__":
    main()
