"""The points card: every line of the sheet gives whole-number points for each answer, and the neighbouring epochs count
a little too.

``fit`` learns a card from labelled nights with PyTorch. The finished card is a small JSON file; using it needs only
NumPy and whole numbers (see checker.py).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from . import ruler
from .checker import Card, Known
from .sheet import Value

STEPS, REACH, TOP = 10, 10, 20  # steps of a points curve, neighbouring epochs on each side, largest number of points
# what lies outside of a known range at either end; the share of ordinary epochs and nights that must pass
TAIL, PASS = 0.005, 0.95


def _steps(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.stack([np.searchsorted(e, column, side="right") for e, column in zip(edges, np.asarray(v, float).T)], 1)


class _Net(torch.nn.Module):
    def __init__(self, lines: int, answers: int, reach: int):
        super().__init__()
        self.points = torch.nn.Parameter(torch.zeros(lines * STEPS, answers))
        self.base = torch.nn.Parameter(torch.zeros(answers))
        self.near = torch.nn.Parameter(0.1 * torch.eye(answers).repeat(2 * reach + 1, 1, 1))
        own = torch.zeros(2 * reach + 1, 1, 1)
        own[reach] = 1
        self.register_buffer("own", own)
        self.register_buffer("eye", torch.eye(answers))

    def table(self) -> torch.Tensor:
        return self.near * (1 - self.own) + self.own * self.eye

    def forward(self, hot: torch.Tensor) -> torch.Tensor:  # (nights, epochs, lines * steps)
        reach = len(self.near) // 2
        # (nights, epochs, answers, neighbours)
        s = F.pad(hot @ self.points, (0, 0, reach, reach)).unfold(1, 2 * reach + 1, 1)
        return self.base + torch.einsum("nekl,lkj->nej", s, self.table())


def _hot(at: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """(nights, epochs, lines) step numbers
    -> (nights, epochs, lines * steps) with a one at each; nothing after the end of a night.
    """
    n = at.shape[-1]
    where = at.long() + torch.arange(n, device=at.device) * STEPS
    return torch.zeros(*at.shape[:-1], n * STEPS, device=at.device).scatter_(
        -1, where, real[..., None].expand(at.shape).float()
    )


def _train(at, y, seen, real, answers, reach, smooth, group, steps_, batch, seed, device, weight):
    torch.manual_seed(seed)
    m = _Net(at.shape[-1], answers, reach).to(device)
    opt = torch.optim.Adam(m.parameters(), 0.02)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_)
    pick = np.random.default_rng(seed)
    keep = _hot(at, real) if device == "cpu" else None  # on a GPU this is made anew for every step, which saves memory
    for _ in range(steps_):
        i = torch.from_numpy(pick.choice(len(at), min(batch, len(at)), replace=False)).to(at.device)
        out = m(_hot(at[i], real[i]) if keep is None else keep[i])
        truth, use = y[i], seen[i]
        loss = (
            F.cross_entropy(out[use], truth[use], weight=weight)
            if truth.dtype == torch.long
            else -(truth[use] * F.log_softmax(out[use], 1)).sum(1).mean()
        )
        p = m.points.view(-1, STEPS, answers)
        loss = (
            loss
            + smooth * (p[:, 1:] - p[:, :-1]).square().sum()
            + 3e-4 * p.square().sum()
            + 1e-3 * m.near.square().sum()
        )
        if group:
            loss = loss + group * (p.square().sum((1, 2)) + 1e-8).sqrt().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return m


def fit(
    tables: list[np.ndarray],
    labels: list[np.ndarray],
    lines: list[Value],
    answers: tuple[str, ...],
    keep: int = 100,
    smooth: float = 0.1,
    reach: int = REACH,
    steps_: int = 200,
    batch: int | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> Card:
    """Learns a card. tables: per night (epochs, lines); labels: per night the answer of each epoch (-1: none), or the
    shares of a teacher.

    First all lines take part and lines without much use are pushed to zero, then the ``keep`` strongest lines are
    learned again alone.
    """
    everything = np.concatenate([t[::4] for t in tables])
    edges = np.quantile(everything, np.linspace(0, 1, STEPS + 1)[1:-1], axis=0).T
    edges = np.array([[float(f"{e:.4g}") for e in row] for row in edges])  # exactly as they will stand in the file
    longest, soft = max(map(len, tables)), labels[0].ndim == 2
    at = np.zeros((len(tables), longest, len(lines)), np.uint8)
    y = (
        np.zeros((len(tables), longest, len(answers)), np.float32)
        if soft
        else np.zeros((len(tables), longest), np.int64)
    )
    seen, real = np.zeros((2, len(tables), longest), bool)
    for i, (t, l) in enumerate(zip(tables, labels)):
        at[i, : len(t)], y[i, : len(t)], seen[i, : len(t)], real[i, : len(t)] = (
            _steps(t, edges),
            (l if soft else np.maximum(l, 0)),
            (True if soft else l >= 0),
            True,
        )
    counts = None if soft else np.bincount(np.concatenate([v[v >= 0] for v in labels]), minlength=len(answers))
    weight = (
        None
        if soft
        else torch.tensor(
            np.sqrt(counts.sum() / (len(answers) * np.maximum(counts, 1))), dtype=torch.float32, device=device
        )
    )
    at, y, seen, real = (torch.from_numpy(v).to(device) for v in (at, y, seen, real))
    batch = batch or min(128, max(8, len(tables) // 4))
    rest = dict(
        answers=len(answers),
        reach=reach,
        smooth=smooth,
        steps_=steps_,
        batch=batch,
        seed=seed,
        device=device,
        weight=weight,
    )
    if keep < len(lines):
        p = _train(at, y, seen, real, group=3e-3, **rest).points.detach().view(len(lines), -1)
        best = torch.sort(p.square().sum(1).topk(keep).indices).values
        at, edges, lines = at[..., best], edges[best.cpu().numpy()], [lines[i] for i in best.tolist()]
    m = _train(at, y, seen, real, group=0.0, **rest)
    p = m.points.detach().cpu().numpy().reshape(len(lines), STEPS, -1)
    unit = TOP / np.abs(p).max()
    whole = lambda v: np.round(np.asarray(v)).astype(np.int64)
    return Card(
        answers,
        lines,
        edges,
        whole(p * unit),
        whole(m.base.detach().cpu().numpy() * unit),
        whole(100 * m.table().detach().cpu().numpy()),
        float(unit),
    )


# ---- what the card knows ----
def night_values(lines: list[Value]) -> list[tuple[str, str]]:
    """What is looked at for a whole night: every measure at every place on the head that the card uses.

    A card without microvolts leaves them out.
    """
    absolute = any(v.scale == 1 for v in lines)
    return [
        (p, m)
        for p in dict.fromkeys(v.place for v in lines)
        if p not in ("chin", "eyes and front")
        for m in ruler.BRAIN
        if absolute or m not in ruler.SCALES
    ]


def _range(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.quantile(rows, [TAIL, 1 - TAIL], axis=0)
    return tuple(np.array([float(f"{v:.4g}") for v in q]) for q in (lo, hi))  # exactly as they will stand in the file


def know(
    tables: list[np.ndarray], nights: np.ndarray, lines: list[Value], few: list[np.ndarray], few_nights: np.ndarray
) -> Known:
    """Ranges from the nights for learning (no labels are needed), and limits so that 95 % of the epochs and of the
    nights for settings pass.
    """
    k = Known(*_range(np.concatenate([t[::4] for t in tables])), 0, night_values(lines), *_range(nights), 0)
    outside = lambda v, lo, hi: int(np.quantile(((v < lo) | (v > hi)).sum(1), PASS, method="higher"))
    k.most, k.night_most = outside(np.concatenate(few), k.low, k.high), outside(few_nights, k.night_low, k.night_high)
    return k


def meet(k: Known, tables: list[np.ndarray], nights: np.ndarray) -> Known:
    """The same after getting to know another laboratory: ranges that also hold its nights.

    No labels are needed; the limits stay.
    """
    (lo, hi), (a, b) = _range(np.concatenate(tables)), _range(nights)
    return Known(
        np.minimum(k.low, lo),
        np.maximum(k.high, hi),
        k.most,
        k.night,
        np.minimum(k.night_low, a),
        np.maximum(k.night_high, b),
        k.night_most,
    )
