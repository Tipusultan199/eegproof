"""Does the proof point at the right place?

When it says that a spindle speaks for stage N2, did an expert mark a spindle there?

The recordings are eight nights in which two experts marked every spindle in ten pieces of three minutes. The card looks
for the strongest place itself (the two seconds with the largest reading). For the reader the most important two seconds
are found by hiding every place in turn. Both are compared with a place picked at random in the same epoch.
"""

from __future__ import annotations

import numpy as np
import torch

from . import ruler, training
from .checker import Card, reasons
from .signals import Recording
from .training import Judge, averages, numbers, usual_powers

SPINDLE = ("spindle", "spindle part", "sigma", "sigma share")
N2 = 2


def marked(r: Recording, who: str) -> np.ndarray:
    """(seconds - 1,) True where the two seconds that start there hold the middle of a spindle marked by this expert."""
    n = r.x.shape[1] // ruler.RATE - 1
    middle = r.extra[f"spindles_{who}"].mean(1)
    start = np.arange(n)[:, None]
    return ((middle >= start) & (middle < start + 2)).any(1)


def scored(r: Recording) -> np.ndarray:
    """Epochs that lie completely inside the pieces that the experts looked through."""
    start = 30 * np.arange(len(r.y))[:, None]
    a, b = r.extra["pieces"].T
    return np.flatnonzero(((start >= a - 1e-6) & (start + 30 <= b + 1e-6)).any(1))


def named(v: np.ndarray, card: Card, epochs: np.ndarray) -> dict[int, str]:
    """Epochs that the card calls N2 and where a spindle reading is among the six strongest reasons for it
    -> the measure of the strongest one.
    """
    out = {}
    for e in epochs:
        why = reasons(v, int(e), card)
        if why["answer"] == card.answers[N2]:
            hit = next((w["measure"] for w in why["lines"] if w["points"] > 0 and w["measure"] in SPINDLE), None)
            if hit:
                out[int(e)] = hit
    return out


def hidden_one_by_one(j: Judge, r: Recording, channels: tuple[str, ...], epochs: np.ndarray, device: str) -> np.ndarray:
    """(epochs, 29): how much the chance of N2 falls (in natural units of the odds) when the reader may not see the two
    seconds that start there.
    """
    from . import reader as R

    kind, area = R.places(channels, device)
    x = torch.from_numpy(r.volts(channels)).to(device)
    normal = usual_powers(x, kind == 2)[None]
    night = averages(j.reader, r, channels, device)
    n, long, out = len(night), training.LONG, []
    with torch.no_grad():
        for e in epochs:
            a = min(max(0, int(e) - 5), max(0, n - 10))  # five minutes around the epoch
            piece = x[:, a * 3000 : (a + 10) * 3000 + 100]
            piece = torch.nn.functional.pad(piece, (0, 30100 - piece.shape[1]))[None]
            z, _ = numbers(j.reader, piece, normal, kind)
            hide = torch.zeros(30, len(channels), 300, dtype=torch.bool, device=device)
            at = (int(e) - a) * 30
            for t in range(29):
                hide[t + 1, :, max(0, at + t - 1) : at + t + 2] = True
            with training.fast(device):
                h = R.averages(j.reader(z.expand(30, -1, -1, -1), kind, area, hide).float(), kind)
                s = min(max(0, int(e) - long // 2), max(0, n - long))
                around = night[s : s + long].expand(30, -1, -1, -1).clone()
                lo, hi = max(s, a), min(s + long, a + 10, n)
                around[:, lo - s : hi - s] = h[:, lo - a : hi - a]
                p = j.night(around)[:, int(e) - s].float().log_softmax(-1)[:, N2].double()
            odds = p - torch.log1p(-p.exp().clamp(max=1 - 1e-7))
            out.append((odds[0] - odds[1:]).cpu().numpy())
    return np.stack(out) if out else np.zeros((0, 29))


def night(r: Recording, v: np.ndarray, card: Card, j: Judge, device: str) -> dict[str, np.ndarray]:
    """For one recording: where the card and the reader point, and where the experts marked spindles."""
    epochs = scored(r)
    marks = np.stack([marked(r, who) for who in ("at", "js")])
    inside = epochs[:, None] * 30 + np.arange(29)
    readings = ruler.brain(ruler.windows(r.volts()[0]))[inside]  # (epochs, 29, measures)
    why = named(v, card, epochs)
    names = list(ruler.BRAIN)
    place = np.array(
        [readings[i, :, names.index(why[int(e)])].argmax() if int(e) in why else -1 for i, e in enumerate(epochs)]
    )
    return dict(
        epochs=epochs,
        card_points_at=place,
        reader_points_at=(drop := hidden_one_by_one(j, r, r.channels, epochs, device)).argmax(1),
        reader_drop=drop.astype(np.float32),
        spindle_part=readings[..., names.index("spindle part")],
        spindle=readings[..., names.index("spindle")],
        marks=marks[:, inside],  # (experts, epochs, 29)
    )


def summary(nights: list[dict[str, np.ndarray]]) -> dict:
    """Hit rates: the place is right when at least one expert (or both) marked a spindle there.

    Intervals over the eight nights.
    """
    from .stats import area, ratio

    people, out = [str(i) for i in range(len(nights))], {}
    for name, need in (("one expert", 1), ("both experts", 2)):
        hits = {k: [] for k in ("card", "reader", "chance", "epochs")}
        for d in nights:
            there = d["marks"].sum(0) >= need
            use = d["card_points_at"] >= 0
            rows = np.flatnonzero(use)
            hits["card"].append(there[rows, d["card_points_at"][rows]].sum())
            hits["reader"].append(there[rows, d["reader_points_at"][rows]].sum())
            hits["chance"].append(there[rows].mean(1).sum())
            hits["epochs"].append(len(rows))
        out[name] = {k: ratio(people, hits[k], hits["epochs"]) for k in ("card", "reader", "chance")} | dict(
            epochs=int(sum(hits["epochs"]))
        )
    pick = lambda k: np.concatenate([d[k].ravel() for d in nights])
    truth = np.concatenate([d["marks"].any(0).ravel() for d in nights])
    out["area under the curve"] = {
        "spindle reading in microvolts": area(pick("spindle"), truth),
        "spindle share of the height": area(pick("spindle_part"), truth),
        "reader, hiding each place": area(pick("reader_drop"), truth),
    }
    a, b = (np.concatenate([d["marks"][i].ravel() for d in nights]) for i in (0, 1))
    out["experts"] = dict(
        places=int(len(truth)),
        marked=float(truth.mean()),
        second_marks_what_first_marks=float(b[a].mean()) if a.any() else np.nan,
    )
    return out
