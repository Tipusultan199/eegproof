"""Attacks on the proofs: errors within the limits of the guarantee, disturbed recordings, and forged sheets."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from . import checker, ruler, sheet
from .checker import AMPLIFIER, READING, Card
from .signals import Recording, pack


def shift(v: np.ndarray, card: Card, gain: float, error: np.ndarray) -> np.ndarray:
    """Readings with an amplifier error and an error for every single reading (as a share; for correlations as a
    difference).
    """
    scale = np.array([line.scale for line in card.lines])
    w = np.where(scale == 1, v * gain, v)
    return np.where(scale < 0, w + error, w * (1 + error))


def worst(
    v: np.ndarray,
    card: Card,
    rng: np.random.Generator,
    rounds: int = 4,
    reading: float = READING,
    amplifier: float = AMPLIFIER,
) -> np.ndarray:
    """(epochs,) True where an attacker who may move every reading within the limits finds another answer.

    The attacker knows the card. For each of 21 amplifier errors it moves every reading to the side that hurts the
    answer most, looks at what the card says then, and adds a few rounds of random errors. An answer with a guarantee
    must survive all of it.
    """
    answer, changed = card.totals(v).argmax(1), np.zeros(len(v), bool)
    lines, reach = np.arange(len(card.lines)), card.reach
    around = np.arange(-reach, reach + 1)
    for gain in np.linspace(1 - amplifier, 1 + amplifier, 21):
        options = [card.steps(shift(v, card, gain, np.full(v.shape, e))) for e in (-reading, 0.0, reading)]
        points = np.stack([card.points[lines, s] for s in options])  # (3, epochs, lines, answers)
        for b in range(len(card.answers)):
            # the lead over answer b, when every reading of the epoch and its neighbours is moved to its worst side
            lead = 100 * (card.base[answer] - card.base[b])
            for i, k in enumerate(around):
                at = np.arange(len(v)) + k
                ok = (at >= 0) & (at < len(v))
                near = card.near[i][:, answer].T - card.near[i][:, b]  # (epochs, answers)
                part = np.einsum("oela,ea->oel", points[:, np.clip(at, 0, len(v) - 1)], near)
                lead = lead + np.where(ok, part.min(0).sum(1), 0)
            changed |= (lead < 0) & (answer != b)
        for _ in range(rounds):
            e = (
                rng.choice([-reading, reading], v.shape)
                if rng.random() < 0.5
                else rng.uniform(-reading, reading, v.shape)
            )
            changed |= card.totals(shift(v, card, gain, e)).argmax(1) != answer
    return changed


# ---- disturbed recordings: what can go wrong in a bedroom or a clinic ----
DISTURBANCES = {
    "amplifier 20 % too low": "all channels times 0.8",
    "amplifier 20 % too high": "all channels times 1.2",
    "amplifier at half": "all channels times 0.5",
    "amplifier at double": "all channels times 2",
    "noise 5 uV": "white noise with 5 uV (standard deviation) on all channels",
    "noise 15 uV": "white noise with 15 uV (standard deviation) on all channels",
    "sweat": "slow waves below 0.4 Hz with 50 uV (standard deviation) on all brain and eye channels",
    "left side lost": "the electrodes F3, C3 and O1 record nothing",
    "loose contact": "every channel is lost for 10 of every 60 seconds, each at other times",
}


def disturb(x: np.ndarray, channels: tuple[str, ...], how: str, rng: np.random.Generator) -> np.ndarray:
    """A copy of a recording (microvolts, 100 Hz) with one of the disturbances."""
    x = np.asarray(x, np.float32)
    if how.startswith("amplifier"):
        return (
            x
            * {
                "amplifier 20 % too low": 0.8,
                "amplifier 20 % too high": 1.2,
                "amplifier at half": 0.5,
                "amplifier at double": 2.0,
            }[how]
        )
    if how.startswith("noise"):
        return x + float(how.split()[1]) * rng.standard_normal(x.shape, np.float32)
    if how == "sweat":
        spectrum = np.zeros((len(x), x.shape[1] // 2 + 1), np.complex64)
        top = int(0.4 * x.shape[1] / ruler.RATE)
        spectrum[:, 1:top] = rng.standard_normal((len(x), top - 1)) + 1j * rng.standard_normal((len(x), top - 1))
        slow = np.fft.irfft(spectrum, x.shape[1], axis=1)
        slow *= 50 / slow.std(1, keepdims=True)
        slow[[i for i, c in enumerate(channels) if c == "chin"]] = 0
        return x + slow.astype(np.float32)
    if how == "left side lost":
        return x * np.array([c not in ("F3", "C3", "O1") for c in channels], np.float32)[:, None]
    if how == "loose contact":
        x = x.copy()
        for row in x:
            for a in range(int(rng.integers(0, 60 * ruler.RATE)), len(row), 60 * ruler.RATE):
                row[a : a + 10 * ruler.RATE] = 0
        return x
    raise ValueError(how)


# ---- forged sheets ----
FORGERIES = (
    "one reading changed by 2 %",
    "the sheet of another epoch",
    "the sheet of another person",
    "another answer",
    "another card",
)


def forge(claim: dict, other: dict, how: str, rng: np.random.Generator, every: int) -> tuple[dict, np.ndarray]:
    """A claim with forged epochs, and which epochs were forged.

    ``every``: distance between two forged epochs (more than the card looks around).
    """
    f = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in claim.items()}
    n = len(f["answers"])
    at = np.arange(int(rng.integers(0, every)), n, every)
    bad = np.zeros(n, bool)
    bad[at] = True
    if how == "one reading changed by 2 %":
        j = rng.integers(0, f["readings"].shape[1], len(at))
        f["readings"][at, j] = f["readings"][at, j] * rng.choice([0.98, 1.02], len(at)) + (f["readings"][at, j] == 0)
    elif how == "the sheet of another epoch":
        f["readings"][at] = claim["readings"][(at + n // 2) % n]
        f["answers"][at] = claim["answers"][(at + n // 2) % n]
    elif how == "the sheet of another person":
        f["readings"][at] = other["readings"][at % len(other["readings"])]
        f["answers"][at] = other["answers"][at % len(other["answers"])]
    elif how == "another answer":
        f["answers"][at] = (f["answers"][at] + rng.integers(1, 5, len(at))) % 5
    elif how == "another card":
        f["card"], bad = "0" * 12, np.ones(n, bool)
    else:
        raise ValueError(how)
    return f, bad


def rejected(verdict: list[str]) -> np.ndarray:
    return np.array([v.startswith("rejected") for v in verdict], bool)


def caught(
    claim: dict, other: dict | None, x: np.ndarray, channels: tuple[str, ...], card: Card, rng: np.random.Generator
) -> dict[str, tuple[int, int]]:
    """For each forgery: how many forged epochs the checker rejected, and how many there were.

    ``other``: a claim about another person, if there is one.
    """
    again = checker.reread(x, channels, card)
    out = {}
    for how in FORGERIES:
        if other is None and how == "the sheet of another person":
            out[how] = (0, 0)
            continue
        f, bad = forge(claim, other, how, rng, 2 * card.reach + 1)
        out[how] = (int(rejected(checker.verdicts(f, *again, card))[bad].sum()), int(bad.sum()))
    return out


# ---- one night each, in worker processes ----


def _sheet(file: str) -> dict[str, np.ndarray]:
    with np.load(file) as z:
        return {k: z[k] for k in z.files if k not in ("y", "person")}


def within(card: str, file: str) -> dict[str, int]:
    """How many answers an attacker could change without leaving the limits: among those with a guarantee, and among the
    others.
    """
    c = Card.load(card)
    v = sheet.values(_sheet(file), c.lines)
    safe, changed = c.lead(v) > 0, worst(
        v, c, np.random.default_rng(zlib.crc32(file.replace("\\", "/").split("/")[-1].encode()))
    )
    return dict(
        proven=int(safe.sum()),
        proven_changed=int((changed & safe).sum()),
        others=int((~safe).sum()),
        others_changed=int((changed & ~safe).sum()),
    )


def forged(card: str, file: str, another: str) -> dict[str, tuple[int, int]]:
    """Forged sheets for one recording: (rejected, forged) for every kind of forgery, and how many honest epochs were
    accepted.
    """
    c, (r, o) = Card.load(card), (Recording.load(f) for f in (file, another))
    honest = checker.proof(r.volts(), r.channels, c)
    bad = rejected(checker.check(honest, r.volts(), r.channels, c))
    other = None if o.person == r.person else checker.proof(o.volts(), o.channels, c)
    return {"honest sheets": (int(bad.sum()), len(bad))} | caught(
        honest, other, r.volts(), r.channels, c, np.random.default_rng(zlib.crc32(r.name.encode()))
    )


def disturbed_recording(file: str | Path, how: str) -> Recording:
    r = Recording.load(file)
    if how != "none":
        r.x = pack(disturb(r.volts(), r.channels, how, np.random.default_rng(zlib.crc32(f"{r.name} {how}".encode()))))
    return r


def disturbed(card: str, file: str, how: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A disturbed recording: points, guaranteed lead, and whether the readings are of the kind that the card knows."""
    c, r = Card.load(card), disturbed_recording(file, how)
    v, u = checker.reread(r.volts(), r.channels, c)
    return c.totals(v).astype(np.int32), c.lead(v), c.known(v, u)
