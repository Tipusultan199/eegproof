"""The settings of a study, read from a small YAML file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from .sources import SOURCES


@dataclass
class Config:
    name: str = "main"
    sources: list[str] = field(default_factory=lambda: list(SOURCES))
    roots: str | None = None  # a folder with the original files, one subfolder per source; None: from the web
    challenge: list[int] | None = None  # nights with and without sleep stages from Boston; None: all
    few: int | None = None  # recordings of every other source; None: all
    test: int = 100  # nights from Boston that nothing is learned from
    check: int = 100  # nights from Boston for choosing settings
    # the reader
    size: dict = field(default_factory=dict)  # see reader.Size
    pretrain_minutes: float = 150
    pretrain_steps: int = 200_000  # at most
    pretrain_batch: int = 64
    gigabytes: float = 12  # GPU memory for recordings
    seeds: int = 3
    teach_minutes: float = 30
    teach_steps: int = 10_000
    teach_batch: int = 8
    probe_steps: int = 400  # for the small readouts on top of the frozen models
    # BrainCodes, trained further
    braincodes_seeds: int = 2  # 0: the study runs without BrainCodes and downloads nothing of it
    braincodes_minutes: float = 60
    braincodes_steps: int = 16_000
    # the points cards
    keep: int = 100
    smooth: list[float] = field(default_factory=lambda: [0.01, 0.03, 0.1, 0.3])
    card_steps: int = 300
    # further questions
    # labelled nights -> how many random choices of them
    curve: dict = field(default_factory=lambda: {10: 2, 30: 2, 100: 1, 300: 1})
    curve_minutes: float = 8
    attacked: int = 20  # nights per test for the attacks within the limits and the forged sheets
    disturbed: int = 40  # nights from Boston and from The Hague

    @staticmethod
    def load(path: str | Path) -> Config:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(d) - {f.name for f in fields(Config)}
        if unknown:
            raise SystemExit(f"{path}: unknown settings {sorted(unknown)}")
        c = Config(**d)
        if set(c.sources) - set(SOURCES):
            raise SystemExit(f"{path}: unknown sources {sorted(set(c.sources) - set(SOURCES))}")
        c.curve = {int(k): int(v) for k, v in c.curve.items()}
        return c

    def dump(self) -> dict:
        return asdict(self)
