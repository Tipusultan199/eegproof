"""Reads sleep stages from the frozen numbers of a foundation model: a linear layer (or one hidden layer) and a table
for the neighbouring epochs.

Every frozen model gets the same probe, with the same choice of settings on the same validation nights.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stats import scores, table

REACH = 10
GRID = dict(decay=(1e-4, 1e-3, 1e-2, 1e-1), hidden=(0, 256))


class Probe(nn.Module):
    def __init__(self, inputs: int, answers: int, hidden: int):
        super().__init__()
        self.register_buffer("middle", torch.zeros(inputs))
        self.register_buffer("spread", torch.ones(inputs))
        self.enter = (
            nn.Sequential(nn.Dropout(0.2), nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(0.2))
            if hidden
            else nn.Identity()
        )
        self.points = nn.Linear(hidden or inputs, answers)
        nn.init.normal_(self.points.weight, std=1e-3)
        near = 0.1 * torch.eye(answers).repeat(2 * REACH + 1, 1, 1)
        near[REACH] = torch.eye(answers)
        self.near = nn.Parameter(near)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # (nights, epochs, inputs)
        h = torch.where(h.isnan(), self.middle, h)  # a group of channels that this recording does not have
        s = self.points(self.enter(((h - self.middle) / self.spread).clamp(-8, 8)))
        return torch.einsum("nekl,lkj->nej", F.pad(s, (0, 0, REACH, REACH)).unfold(1, 2 * REACH + 1, 1), self.near)


def train(
    h: list[np.ndarray],
    y: list[np.ndarray],
    answers: int,
    decay: float,
    hidden: int,
    device: str,
    steps: int = 400,
    batch: int = 24,
    long: int = 200,
    seed: int = 0,
) -> Probe:
    torch.manual_seed(seed)
    m = Probe(h[0].shape[1], answers, hidden).to(device)
    some = torch.from_numpy(np.concatenate([v[::5] for v in h]).astype(np.float32))
    m.middle, m.spread = some.mean(0).to(device), (some.std(0) + 1e-5).to(device)
    data = [(torch.from_numpy(a).to(device), torch.from_numpy(b.astype(np.int64)).to(device)) for a, b in zip(h, y)]
    counts = np.bincount(np.concatenate([v[v >= 0] for v in y]), minlength=answers)
    weight = torch.tensor(np.sqrt(counts.sum() / (answers * np.maximum(counts, 1))), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in m.parameters() if p.dim() == 2], weight_decay=decay * 100),
            dict(params=[p for p in m.parameters() if p.dim() != 2], weight_decay=0.0),
        ],
        3e-3,
    )
    plan, pick = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps), np.random.default_rng(seed)
    m.train()
    for _ in range(steps):
        x, t = [], []
        for i in pick.integers(0, len(data), batch):
            a, b = data[i]
            s = int(pick.integers(0, max(1, len(b) - long + 1)))
            x.append(F.pad(a[s : s + long].float(), (0, 0, 0, max(0, long - len(b) + s))))
            t.append(F.pad(b[s : s + long], (0, max(0, long - len(b) + s)), value=-1))
        loss = F.cross_entropy(
            m(torch.stack(x)).flatten(0, 1), torch.stack(t).flatten(), weight=weight, ignore_index=-1
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        plan.step()
    return m.eval()


@torch.no_grad()
def read(m: Probe, h: np.ndarray, device: str) -> np.ndarray:
    """(epochs, answers): logarithms of the chances for one recording."""
    return m(torch.from_numpy(h).to(device).float()[None])[0].log_softmax(-1).cpu().numpy()


def kappa(m: Probe, h: list[np.ndarray], y: list[np.ndarray], device: str) -> float:
    return float(scores(sum(table(b, read(m, a, device).argmax(1), m.points.out_features) for a, b in zip(h, y)))[1])


def best(h, y, h_check, y_check, answers: int, device: str, **more) -> tuple[Probe, dict]:
    """Tries every setting of GRID and keeps the one with the best agreement on the validation nights."""
    tried = []
    for decay, hidden in itertools.product(*GRID.values()):
        m = train(h, y, answers, decay, hidden, device, **more)
        tried.append((kappa(m, h_check, y_check, device), dict(decay=decay, hidden=hidden), m))
    k, setting, m = max(tried, key=lambda t: t[0])
    return m, dict(setting, validation_kappa=round(k, 4))
