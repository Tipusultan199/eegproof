"""A small reader for EDF and EDF+ files (European Data Format), the common format of sleep and EEG recordings."""

from __future__ import annotations

import re

import numpy as np


class Edf:
    def __init__(self, raw: bytes):
        self.raw, n = raw, int(raw[252:256])
        table = raw[256 : 256 * (n + 1)]

        def column(start: int, width: int) -> list[str]:
            return [
                table[start * n + i * width : start * n + (i + 1) * width].decode("latin-1").strip() for i in range(n)
            ]

        self.labels, self.units = column(0, 16), column(96, 8)
        lo, hi, dlo, dhi = (np.array([float(v or 0) for v in column(s, 8)]) for s in (104, 112, 120, 128))
        self.samples = np.array([int(v) for v in column(216, 8)])
        self.seconds = float(raw[244:252])
        self.start = 256 * (n + 1)
        whole = (len(raw) - self.start) // (2 * int(self.samples.sum()))
        said = int(raw[236:244])
        self.records = min(said, whole) if said > 0 else whole  # a file can be shorter than its header says
        with np.errstate(divide="ignore", invalid="ignore"):
            self.gain = np.where(dhi > dlo, (hi - lo) / (dhi - dlo), 1.0)
        self.offset = lo - self.gain * dlo
        self.at = np.concatenate([[0], np.cumsum(self.samples)])

    def rate(self, label: str) -> float:
        return self.samples[self.labels.index(label)] / self.seconds

    def _blocks(self) -> np.ndarray:
        return np.frombuffer(self.raw, "<i2", self.records * self.at[-1], self.start).reshape(self.records, -1)

    def signal(self, label: str) -> np.ndarray:
        """One channel in microvolts (channels in millivolts or volts are converted)."""
        i = self.labels.index(label)
        factor = {"mV": 1e3, "V": 1e6}.get(self.units[i], 1.0)
        return (
            (self._blocks()[:, self.at[i] : self.at[i + 1]].reshape(-1) * self.gain[i] + self.offset[i]) * factor
        ).astype(np.float32)

    def notes(self) -> list[tuple[float, float, str]]:
        """EDF+ annotations: start (s), length (s), text."""
        out = []
        for i, name in enumerate(self.labels):
            if name == "EDF Annotations":
                text = self._blocks()[:, self.at[i] : self.at[i + 1]].tobytes().decode("utf-8", "replace")
                for start, long, words in re.findall(
                    r"([+-]\d+(?:\.\d*)?)(?:\x15(\d+(?:\.\d*)?))?\x14([^\x00]*)\x14\x00", text
                ):
                    out += [(float(start), float(long or 0), w) for w in words.split("\x14") if w]
        return out
