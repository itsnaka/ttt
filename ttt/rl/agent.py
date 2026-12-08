"""RLPolicy: plays the game with a PolicyNet, optionally recording its decisions."""
from __future__ import annotations

import os
import zlib
from typing import Dict, List

import numpy as np
import torch

from ..config import GameConfig
from ..policies import Policy
from .features import Memory, decode, featurize, legal_mask
from .model import PolicyNet, load

_CACHE: Dict[str, PolicyNet] = {}


class RLPolicy(Policy):
    """Maximises expected points (win = 1, n-way draw = 0.5/n) as learned by PPO.

    Team actions it picks take effect at once and it is asked again (see runner).
    Its friendliness book (0-10 per other tank) is the network's friendliness head,
    refreshed at every decision. On the jury it uses the default vote
    (Policy.vote), which reads that book."""

    def __init__(self, model: PolicyNet, name: str = "rl", record: bool = False, greedy: bool = False):
        self.model = model
        self.name = name
        self.record = record
        self.greedy = greedy
        self.steps: List[dict] = []

    @staticmethod
    def from_path(path: str, **kw) -> "RLPolicy":
        if path not in _CACHE:
            _CACHE[path] = load(path)
        kw.setdefault("name", "rl-" + (os.path.basename(os.path.dirname(os.path.abspath(path))) or "agent"))
        return RLPolicy(_CACHE[path], **kw)

    def reset(self, pid: int, cfg: GameConfig, seed) -> None:
        super().reset(pid, cfg, seed)
        self.mem = Memory(pid)
        self.steps = []
        self.gen = torch.Generator().manual_seed(zlib.crc32(("%s-%d" % (seed, pid)).encode()))
        self.h = self.model.initial_state(1)

    def act(self, obs):
        self.mem.update(obs)
        planes, scalars = featurize(obs, self.mem, self.cfg)
        mask = legal_mask(obs, self.cfg)
        h_in = self.h
        with torch.no_grad():
            logits, value, self.h, friend = self.model.step(
                torch.from_numpy(planes)[None], torch.from_numpy(scalars)[None], torch.from_numpy(mask)[None], h_in)
            logits = logits[0]
            if self.greedy:
                idx = int(torch.argmax(logits))
            else:
                idx = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
            logp = float(torch.log_softmax(logits, -1)[idx])
        # My friendliness book: the network's current read on every tank I can see.
        n = self.cfg.board_size
        cells = np.full(self.cfg.num_players, -1, dtype=np.int16)
        for t in obs["tanks"]:
            if t["id"] != self.pid:
                cells[t["id"]] = t["y"] * n + t["x"]
                self.friendliness[t["id"]] = round(10.0 * float(friend[0, cells[t["id"]]]), 2)
        if self.record:
            self.steps.append({"planes": planes.astype(np.float16), "scalars": scalars, "mask": mask,
                               "action": idx, "logp": logp, "value": float(value[0]), "h": h_in[0].numpy(),
                               "tick": obs["tick"], "cells": cells})
        return decode(idx, obs, self.cfg)
