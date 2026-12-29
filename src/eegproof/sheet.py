"""The sheet of a night: what the ruler reads in every 30 seconds, for each place on the head."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ruler

EPOCH = 30  # seconds
SILENT = 0.5  # microvolts: a window that is flatter than this has recorded nothing
PLACES = {
    "front": ("F3", "F4", "AF7", "AF8", "Fpz"),
    "middle": ("C3", "C4"),
    "back": ("O1", "O2", "Oz"),
    "eye": ("E1",),
    "chin": ("chin",),
}
STATS = {"mean": "average", "max": "largest", "min": "smallest"}
MEASURES = {p: tuple(ruler.MUSCLE if p == "chin" else ruler.BRAIN) for p in PLACES} | {
    "eyes and front": tuple(ruler.FOLLOW)
}


def by_epoch(m: np.ndarray, epochs: int) -> np.ndarray:
    """(channels, windows, ...)
    -> (channels, epochs, 29, ...): only the windows that lie completely inside the 30 seconds.
    """
    return m[:, np.arange(epochs)[:, None] * EPOCH + np.arange(EPOCH - 1)]


def three(m: np.ndarray, there: np.ndarray) -> np.ndarray:
    """(channels, epochs, 29, measures)
    -> (epochs, measures, 3): average, largest and smallest value of the windows, averaged over the electrodes.

    ``there`` (channels, epochs, 29) says where something was recorded. Other windows do not count, and an electrode
    without any such window in an epoch is left out of its average. If no electrode is left, all values are 0.
    """
    w, n = there[..., None], there.sum(2)[..., None]
    rows = np.stack(
        [np.where(w, m, 0).sum(2) / np.maximum(n, 1), np.where(w, m, -np.inf).max(2), np.where(w, m, np.inf).min(2)], -1
    )
    use = (n > 0)[..., None]
    return (np.where(use, rows, 0).sum(0, dtype=np.float64) / np.maximum(use.sum(0), 1)).astype(np.float32)


def _in_parts(tool, *w: np.ndarray, size: int = 1024) -> np.ndarray:
    """The same numbers, a few minutes at a time: small arrays are much faster to work with."""
    return np.concatenate([tool(*(v[i : i + size] for v in w)) for i in range(0, len(w[0]), size)])


def measure(x: np.ndarray, channels: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Whole recording (channels, samples) in microvolts at 100 Hz
    -> one table (epochs, measures, 3) for every place that has an electrode.
    """
    n = x.shape[1] // (EPOCH * ruler.RATE)
    w = dict(zip(channels, ruler.windows(np.asarray(x[:, : n * EPOCH * ruler.RATE], np.float32))))
    out, there = {}, {}
    for place, wanted in PLACES.items():
        have = [w[c] for c in wanted if c in w]
        if have:
            m = by_epoch(np.stack([_in_parts(ruler.muscle if place == "chin" else ruler.brain, v) for v in have]), n)
            there[place] = m[..., 0] >= SILENT  # the first measure is the height
            out[place] = three(m, there[place])
    if "front" in out and "E1" in w:
        front = np.mean(
            [x[channels.index(c), : n * EPOCH * ruler.RATE] for c in PLACES["front"] if c in w], 0, np.float32
        )
        r = by_epoch(_in_parts(ruler.follow, w["E1"], ruler.windows(front))[None, :, None], n)
        out["eyes and front"] = three(r, there["eye"] & there["front"].any(0, keepdims=True))
    return out


def silent(night: dict[str, np.ndarray]) -> np.ndarray:
    """(epochs,) True where no electrode on the head recorded anything."""
    return np.all([night[p][:, 0, 0] < SILENT for p in ("front", "middle", "back") if p in night], 0)


@dataclass(frozen=True)
class Value:
    """One line of the sheet."""

    place: str
    measure: str
    stat: str
    usual: bool = False  # as a multiple of what is usual for this person in this night

    @property
    def scale(self) -> int:
        """1: changes with the amplifier, 0: a ratio, -1: a correlation."""
        return -1 if self.measure == "follow" else int(self.measure in ruler.SCALES and not self.usual)

    @property
    def unit(self) -> str:
        return (
            "× usual"
            if self.usual
            else {"uV": "µV", "uV/s": "µV/s"}.get(ruler.UNIT[self.measure], ruler.UNIT[self.measure])
        )

    def __str__(self) -> str:
        return f"{STATS[self.stat]} {ruler.LABEL[self.measure]}" + (
            "" if self.place in ("chin", "eyes and front") else f", {self.place}"
        )

    def dump(self) -> list:
        return [self.place, self.measure, self.stat, self.usual]


def lines(places: tuple[str, ...] = tuple(PLACES), usual: bool = True, absolute: bool = True) -> list[Value]:
    """All lines a sheet can have with these places."""
    if {"front", "eye"} <= set(places):
        places = (*places, "eyes and front")
    out = []
    for p in places:
        for m in MEASURES[p]:
            for s in STATS:
                if absolute or m not in ruler.SCALES:
                    out.append(Value(p, m, s))
                if usual and m in ruler.SCALES:
                    out.append(Value(p, m, s, True))
    return out


def usual(table: np.ndarray, place: str) -> np.ndarray:
    """What is usual in this night: the middle value of all epochs with a signal.

    For the chin: the calmest tenth, because muscle tone is judged against it.
    """
    rows = table[table[:, 0, 0] >= SILENT, :, 0]
    return np.percentile(rows, 10 if place == "chin" else 50, axis=0) if len(rows) else np.zeros(table.shape[1])


def nightly(night: dict[str, np.ndarray], wanted: list[tuple[str, str]]) -> np.ndarray:
    """(values,): what is usual in this night, for each wanted (place, measure)."""
    base = {p: usual(night[p], p) for p in dict.fromkeys(p for p, _ in wanted)}
    return np.array([base[p][MEASURES[p].index(m)] for p, m in wanted])


def values(night: dict[str, np.ndarray], wanted: list[Value], base: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """(epochs, lines) for the wanted lines.

    ``base``: what is usual, if it is already known from the whole night and this is only a part.
    """
    base = base or {p: usual(t, p) for p, t in night.items() if p in PLACES}
    out = []
    for v in wanted:
        i = MEASURES[v.place].index(v.measure)
        column = night[v.place][:, i, list(STATS).index(v.stat)]
        if v.usual:
            column = column / base[v.place][i] if base[v.place][i] > 1e-6 else np.ones_like(column)
        out.append(column)
    return np.stack(out, 1).astype(np.float32)
