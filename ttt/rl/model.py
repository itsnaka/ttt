"""Policy/value network: a residual CNN over the board plus a recurrent core.

    board planes ──CNN──► feature map ──pool──► fc ──► GRU ──► h (memory)
                              │                               │
                              └──── + h, broadcast ◄──────────┘
                                         │
                         9 board-shaped heads (shoot, give, invite, ... at each cell)
                         + a friendliness head: my 0-10 score for the tank on each cell
    h ──► 13 global action logits, value

The friendliness head is the agent's own book on the other tanks. It is trained
to predict how each tank will actually treat this agent over the rest of the
game (AP it gives versus hits it lands; 0 if it kills the agent). So the agent
forms its own suspicions from everything it has seen; nobody hands it rules.

The GRU carries memory from one decision to the next within a game, so the agent
can learn patterns over time (who kept their word, who went quiet, who turned)
instead of relying only on the hand-made counts in features.py.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import HEADS, N_GLOBAL, PLANES, SCALARS

NEG = -1e9


class PolicyNet(nn.Module):
    def __init__(self, board_size: int = 15, hidden: int = 48, blocks: int = 3, memory: int = 128):
        super().__init__()
        self.board_size = board_size
        self.hidden = hidden
        self.n_blocks = blocks
        self.memory = memory
        self.inp = nn.Conv2d(PLANES, hidden, 3, padding=1)
        self.scal = nn.Linear(SCALARS, hidden)
        self.blocks = nn.ModuleList(nn.Conv2d(hidden, hidden, 3, padding=1) for _ in range(blocks))
        self.fc = nn.Sequential(nn.Linear(2 * hidden + SCALARS, memory), nn.ReLU())
        self.core = nn.GRU(memory, memory, batch_first=True)
        self.film = nn.Linear(memory, hidden)
        self.heads = nn.Conv2d(hidden, len(HEADS), 1)
        self.friend = nn.Conv2d(hidden, 1, 1)
        self.glob = nn.Linear(memory, N_GLOBAL)
        self.value = nn.Linear(memory, 1)

    def initial_state(self, batch: int = 1) -> torch.Tensor:
        return torch.zeros(batch, self.memory)

    def forward(self, planes, scalars, mask, h0: Optional[torch.Tensor] = None):
        """Sequences: planes [B,T,C,N,N], scalars [B,T,S], mask [B,T,A], h0 [B,M].
        Returns logits [B,T,A], value [B,T], h [B,M] (state after the last step),
        and friendliness [B,T,N*N] in 0..1 (x10 for the 0-10 score of the tank on each cell)."""
        B, T = planes.shape[:2]
        if h0 is None:
            h0 = self.initial_state(B).to(planes.device)
        p = planes.reshape(B * T, *planes.shape[2:])
        s = scalars.reshape(B * T, -1)
        x = F.relu(self.inp(p) + self.scal(s)[:, :, None, None])
        for b in self.blocks:
            x = F.relu(x + b(x))
        z = self.fc(torch.cat([x.mean((2, 3)), x.amax((2, 3)), s], dim=1)).reshape(B, T, -1)
        hs, hT = self.core(z, h0[None].contiguous())
        hs_flat = hs.reshape(B * T, -1)
        y = F.relu(x + self.film(hs_flat)[:, :, None, None])
        logits = torch.cat([self.glob(hs_flat), self.heads(y).flatten(1)], dim=1).reshape(B, T, -1)
        logits = logits.masked_fill(~mask, NEG)
        friend = torch.sigmoid(self.friend(y)).reshape(B, T, -1)
        return logits, self.value(hs_flat).reshape(B, T), hT[0], friend

    def step(self, planes, scalars, mask, h):
        """One decision: planes [B,C,N,N] ... h [B,M] -> logits [B,A], value [B], new h, friendliness [B,N*N]."""
        logits, v, h, f = self.forward(planes[:, None], scalars[:, None], mask[:, None], h)
        return logits[:, 0], v[:, 0], h, f[:, 0]

    def spec(self) -> dict:
        return {"board_size": self.board_size, "hidden": self.hidden, "blocks": self.n_blocks,
                "memory": self.memory}


def save(model: PolicyNet, path: str, **extra) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"spec": model.spec(), "state_dict": state, **extra}, path)


def load(path: str) -> PolicyNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PolicyNet(**ck["spec"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m
