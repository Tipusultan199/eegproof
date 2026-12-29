"""The checker: decides whether an answer is proven. NumPy and whole numbers only; there is no model in here.

An answer is a claim about 30 seconds of a recording. Its proof is the sheet (what the ruler reads) and the points card.
The checker

1. measures the recording again and compares every reading with the claim, 2. adds the points again and looks whether
the answer follows, 3. works out the worst case: could the answer change if every reading were a little off, and the
amplifier too high or too low? 4. looks whether the recording is of the kind that the card knows: are the readings, and
what is usual in this night, inside the ranges that the card has seen? With strong noise, a lost electrode or a wrong
unit they are not.

Only an answer that survives all four is called proven.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import sheet
from .sheet import Value

# errors the guarantee covers (1 % of every reading, 20 % of the amplifier); fineness of the search
READING, AMPLIFIER, SLICE = 0.01, 0.20, 0.02
SAME = 0.005  # a claimed reading must agree with the new one within half a percent


@dataclass
class Known:
    """What a card has seen: the range that holds 99 % of the epochs for every line, and the range that holds 99 % of
    the nights for what is usual in a night. ``most`` and ``night_most``: how many values may lie outside before a
    recording counts as unusual.
    """

    low: np.ndarray  # (lines,)
    high: np.ndarray
    most: int
    night: list[tuple[str, str]]  # places and measures
    night_low: np.ndarray
    night_high: np.ndarray
    night_most: int

    def epochs(self, v: np.ndarray) -> np.ndarray:
        """(epochs,) True where the readings are of the kind that the card knows."""
        return ((v < self.low) | (v > self.high)).sum(1) <= self.most

    def whole(self, u: np.ndarray) -> bool:
        """The same question for the night as a whole."""
        return bool(((u < self.night_low) | (u > self.night_high)).sum() <= self.night_most)

    def __call__(self, v: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.epochs(v) & self.whole(u)

    def dump(self) -> dict:
        return dict(
            low=self.low.tolist(),
            high=self.high.tolist(),
            most=self.most,
            night=[list(p) for p in self.night],
            night_low=self.night_low.tolist(),
            night_high=self.night_high.tolist(),
            night_most=self.night_most,
        )

    @staticmethod
    def of(d: dict) -> Known:
        return Known(
            np.array(d["low"], float),
            np.array(d["high"], float),
            d["most"],
            [tuple(p) for p in d["night"]],
            np.array(d["night_low"], float),
            np.array(d["night_high"], float),
            d["night_most"],
        )


@dataclass
class Card:
    """Points for each answer: whole numbers for every step of every line, and how much the neighbouring epochs count
    (in percent).
    """

    answers: tuple[str, ...]
    lines: list[Value]
    edges: np.ndarray  # (lines, steps - 1): where the next step begins
    points: np.ndarray  # (lines, steps, answers), whole numbers
    base: np.ndarray  # (answers,), whole numbers
    near: np.ndarray  # (2 * reach + 1, answers, answers), whole percent; the epoch itself counts fully
    unit: float = 1.0  # points per natural unit of the logarithm of the odds
    known: Known | None = None  # without it, the fourth question is not asked
    _worst: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def reach(self) -> int:
        return len(self.near) // 2

    def dump(self) -> dict:
        return dict(
            answers=list(self.answers),
            lines=[v.dump() for v in self.lines],
            edges=self.edges.tolist(),
            points=self.points.tolist(),
            base=self.base.tolist(),
            near=self.near.tolist(),
            unit=round(self.unit, 4),
            known=self.known and self.known.dump(),
        )

    @staticmethod
    def of(d: dict) -> Card:
        whole = lambda k: np.array(d[k], np.int64)
        return Card(
            tuple(d["answers"]),
            [Value(*v) for v in d["lines"]],
            np.array(d["edges"], float),
            whole("points"),
            whole("base"),
            whole("near"),
            d["unit"],
            Known.of(d["known"]) if d.get("known") else None,
        )

    @staticmethod
    def load(path: str | Path) -> Card:
        return Card.of(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.dump(), separators=(",", ":")), encoding="utf-8")

    def name(self) -> str:
        """Fingerprint of the card: a proof belongs to exactly one card."""
        return hashlib.sha256(json.dumps(self.dump(), sort_keys=True).encode()).hexdigest()[:12]

    # ---- adding points ----
    def steps(self, v: np.ndarray) -> np.ndarray:
        """(epochs, lines) readings -> the step of the points curve each reading is on."""
        return np.stack(
            [np.searchsorted(e, column, side="right") for e, column in zip(self.edges, np.asarray(v, float).T)], 1
        )

    def totals(self, v: np.ndarray) -> np.ndarray:
        """(epochs, answers): points of every answer for each epoch of one recording, times 100.

        Whole-number arithmetic.
        """
        own = self.points[np.arange(len(self.lines)), self.steps(v)].sum(1)
        n, reach = len(own), self.reach
        padded = np.zeros((n + 2 * reach, own.shape[1]), np.int64)
        padded[reach : n + reach] = own
        return 100 * self.base + sum(padded[i : i + n] @ self.near[i] for i in range(2 * reach + 1))

    # ---- worst case ----
    def _least(self, a: int, b: int) -> np.ndarray:
        """(lines, first step, last step, neighbours): the smallest advantage of answer a over b between two steps of a
        line.
        """
        if (a, b) not in self._worst:
            d = np.einsum("jsc,lc->jsl", self.points, self.near[:, :, a] - self.near[:, :, b])
            k = d.shape[1]
            r = np.zeros((len(d), k, k, d.shape[2]), np.int64)
            for u in range(k):
                r[:, u, u] = d[:, u]
                for v in range(u + 1, k):
                    r[:, u, v] = np.minimum(r[:, u, v - 1], d[:, v])
            self._worst[a, b] = r
        return self._worst[a, b]

    def lead(self, v: np.ndarray, reading: float = READING, amplifier: float = AMPLIFIER) -> np.ndarray:
        """(epochs,): the smallest lead (points times 100) that the answer of each epoch can have over any other answer,
        when at the same time

        * every single reading of the epoch and its neighbours may be off by the share ``reading`` (correlations by that
        amount), and * all readings in microvolts may be too high or too low together by up to the share ``amplifier``.

        The range of the amplifier is cut into thin slices. Within a slice each reading can be anywhere in a small
        interval, and each line takes its worst step there. The real lead can never be smaller than this number, so a
        lead above 0 is a guarantee. (docs/METHODS.md has the proof.) The intervals are one part in a billion wider than
        they need to be, so that rounding cannot break it.
        """
        v, reading = np.asarray(v, float), reading + 1e-9
        n, reach, lines = len(v), self.reach, np.arange(len(self.lines))
        scale = np.array([line.scale for line in self.lines])
        answer = self.totals(v).argmax(1)
        cuts = np.linspace(1 - amplifier, 1 + amplifier, max(1, round(2 * amplifier / SLICE)) + 1)
        least = np.full(n, np.iinfo(np.int64).max)
        for g0, g1 in zip(cuts[:-1], cuts[1:]):
            low, high = np.where(scale == 1, v * g0, v), np.where(scale == 1, v * g1, v)
            first = self.steps(low - np.where(scale < 0, reading, reading * np.abs(low)))
            last = self.steps(high + np.where(scale < 0, reading, reading * np.abs(high)))
            for a in np.unique(answer):
                mine = np.flatnonzero(answer == a)
                near = (
                    np.flatnonzero(np.convolve(answer == a, np.ones(2 * reach + 1), "same") > 0)
                    if n > 2 * reach
                    else np.arange(n)
                )
                for b in range(len(self.answers)):
                    if b == a:
                        continue
                    s = np.zeros((n + 2 * reach, 2 * reach + 1), np.int64)
                    s[near + reach] = self._least(a, b)[lines, first[near], last[near]].sum(1)
                    worst = 100 * (self.base[a] - self.base[b]) + sum(s[mine + i, i] for i in range(2 * reach + 1))
                    least[mine] = np.minimum(least[mine], worst)
        return least


def reread(x: np.ndarray, channels: tuple[str, ...], card: Card) -> tuple[np.ndarray, np.ndarray]:
    """What the ruler reads in this recording (microvolts at 100 Hz): (epochs, lines) for the lines of this card, and
    what is usual in this night.
    """
    night = sheet.measure(x, channels)
    return sheet.values(night, card.lines), sheet.nightly(night, card.known.night if card.known else [])


def proof(x: np.ndarray, channels: tuple[str, ...], card: Card) -> dict:
    """The claim for a whole recording: readings, answers and the card they belong to."""
    v = reread(x, channels, card)[0]
    return dict(card=card.name(), readings=v, answers=card.totals(v).argmax(1))


PROVEN, OPEN, UNUSUAL = "proven", "not proven: a small error could change it", "not proven: unusual recording"
FALSE_READING, FALSE_ANSWER, FALSE_CARD = (
    "rejected: a reading is wrong",
    "rejected: the answer does not follow",
    "rejected: another card",
)


def verdicts(
    claim: dict,
    again: np.ndarray,
    usual: np.ndarray,
    card: Card,
    reading: float = READING,
    amplifier: float = AMPLIFIER,
) -> list[str]:
    """One verdict for every epoch, given a claim and what the checker has read itself (see ``reread``)."""
    v = np.asarray(claim["readings"], float)
    if claim["card"] != card.name() or v.shape != again.shape or len(claim["answers"]) != len(again):
        return [FALSE_CARD] * len(again)
    scale = np.array([line.scale for line in card.lines])
    # "not within" also catches missing numbers
    wrong = ~(np.abs(v - again) <= np.where(scale < 0, SAME, SAME * np.abs(again)) + 1e-9)
    touched = np.convolve(wrong.any(1), np.ones(2 * card.reach + 1), "full")[card.reach : card.reach + len(again)] > 0
    totals, safe = card.totals(again), card.lead(again, reading, amplifier) > 0
    follows = totals.argmax(1) == np.asarray(claim["answers"])
    ordinary = card.known(again, usual) if card.known else np.ones(len(again), bool)
    return [
        FALSE_READING if t else FALSE_ANSWER if not f else UNUSUAL if not o else PROVEN if s else OPEN
        for t, f, o, s in zip(touched, follows, ordinary, safe)
    ]


def check(
    claim: dict,
    x: np.ndarray,
    channels: tuple[str, ...],
    card: Card,
    reading: float = READING,
    amplifier: float = AMPLIFIER,
) -> list[str]:
    """Measures the recording again and gives one verdict for every epoch."""
    return verdicts(claim, *reread(x, channels, card), card, reading, amplifier)


def reasons(v: np.ndarray, epoch: int, card: Card, most: int = 6) -> dict:
    """Why this answer and not the next best one: the lines that speak most for and against it, in points."""
    totals = card.totals(v)[epoch]
    first, second = np.argsort(-totals, kind="stable")[:2]
    points = card.points[np.arange(len(card.lines)), card.steps(v[epoch : epoch + 1])[0]]
    lead = points[:, first] - points[:, second]
    order = np.argsort(-np.abs(lead), kind="stable")
    own = card.base[first] - card.base[second] + lead.sum()
    return dict(
        answer=card.answers[first],
        instead_of=card.answers[second],
        lead=int(totals[first] - totals[second]) / 100,
        this_epoch=int(own),
        neighbours=int(totals[first] - totals[second]) / 100 - int(own),
        lines=[
            dict(
                line=str(card.lines[j]),
                measure=card.lines[j].measure,
                reading=float(v[epoch, j]),
                unit=card.lines[j].unit,
                points=int(lead[j]),
            )
            for j in order[:most]
            if lead[j]
        ],
    )
