"""Recordings as the whole project keeps them: microvolts at 100 Hz, stored as whole numbers of 0.1 microvolt."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import firwin, resample_poly

RATE, UNIT = 100, 0.1  # Hz, microvolts per stored step


def to_100hz(x: np.ndarray, rate: float) -> np.ndarray:
    """Resamples along the last axis; passes up to 45 Hz and stops everything that would fold back below it."""
    rate = int(round(rate))
    x = np.nan_to_num(np.asarray(x, np.float32))
    if rate == RATE:
        return x
    g = gcd(rate, RATE)
    up, down = RATE // g, rate // g
    n = 40 * max(up, down) + 1
    return resample_poly(
        x,
        up,
        down,
        axis=-1,
        window=firwin(n, 0.96 / max(up, down), window=("kaiser", 6.0)) if down > up else ("kaiser", 5.0),
    ).astype(np.float32)


@dataclass
class Recording:
    """One night, or one hour, with its labels. ``y`` holds one label per epoch and -1 where there is none."""

    name: str
    person: str
    channels: tuple[str, ...]
    x: np.ndarray  # (channels, samples), int16, steps of 0.1 microvolt
    y: np.ndarray  # (epochs,) or (experts, epochs), int8
    extra: dict = field(default_factory=dict)  # small arrays that only some sources have

    def volts(self, channels: tuple[str, ...] | None = None) -> np.ndarray:
        """Microvolts as 32-bit numbers."""
        pick = slice(None) if channels is None else [self.channels.index(c) for c in channels]
        return self.x[pick].astype(np.float32) * UNIT

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f"{self.name}.part.npz"
        np.savez(part, x=self.x, y=self.y, channels=np.array(self.channels), person=np.array(self.person), **self.extra)
        part.replace(folder / f"{self.name}.npz")

    @staticmethod
    def load(path: str | Path) -> Recording:
        with np.load(path) as z:
            known = {"x", "y", "channels", "person"}
            return Recording(
                Path(path).stem,
                str(z["person"]),
                tuple(z["channels"].tolist()),
                z["x"],
                z["y"],
                {k: z[k] for k in z.files if k not in known},
            )


def recorded(r: Recording, least: float = 0.05) -> tuple[str, ...]:
    """The channels that recorded something (at least half a microvolt high) in at least 5 % of the time; all of them if
    none is left.
    """
    n = r.x.shape[1] // (2 * RATE)
    w = r.x[:, : n * 2 * RATE].reshape(len(r.x), n, -1)
    alive = ((w.max(-1).astype(np.int32) - w.min(-1)) * UNIT >= 0.5).mean(-1) >= least
    return tuple(c for c, a in zip(r.channels, alive) if a) or r.channels


# Some laboratories record between two electrodes on the head instead of against the ear. From a full recording the same
# can be made:
# front minus middle, and middle minus back, on both sides. The pairs keep the name of their outer electrode.
PAIRS = {"F3": ("F3", "C3"), "F4": ("F4", "C4"), "O1": ("C3", "O1"), "O2": ("C4", "O2")}


def pairs(r: Recording) -> Recording:
    v = dict(zip(r.channels, r.x.astype(np.int32)))
    x = np.stack([v[a] - v[b] for a, b in PAIRS.values()])
    return Recording(r.name, r.person, tuple(PAIRS), np.clip(x, -32767, 32767).astype(np.int16), r.y, r.extra)


def pack(microvolts: np.ndarray) -> np.ndarray:
    """Whole numbers of 0.1 microvolt; what does not fit (more than 3.2 millivolts) is cut off."""
    return np.clip(np.round(microvolts / UNIT), -32767, 32767).astype(np.int16)
