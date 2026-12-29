"""How long does one night of eight hours take on a single processor core, and how big is each system?"""

from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np
import torch

from . import checker, training
from .signals import Recording


def _processor() -> str:
    try:
        rows = Path("/proc/cpuinfo").read_text().splitlines()
        return next(r.split(":", 1)[1].strip() for r in rows if r.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def measure(study, epochs: int = 120, times: int = 3) -> dict:
    """The card reads and proves a whole night; the networks read the first hour, because they would take minutes for a
    night.
    """
    from .study import HEAD, load_judge

    test = "boston"
    night = Recording.load(study.file("challenge", study.tests[test][0]))
    hours, c = len(night.y) / 120, study.card("full")
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:

        def clock(work, repeat: int = times) -> float:
            t = []
            for _ in range(repeat):
                a = time.perf_counter()
                work()
                t.append(time.perf_counter() - a)
            return float(np.median(t))

        x = night.volts()
        v = checker.reread(x, night.channels, c)[0]
        out = {"processor": _processor(), "seconds for eight hours": {}}
        rows = out["seconds for eight hours"]
        rows["card: read the night and answer"] = (
            clock(lambda: c.totals(checker.reread(x, night.channels, c)[0])) * 8 / hours
        )
        rows["card: work out the guarantee"] = clock(lambda: c.lead(v)) * 8 / hours
        part = Recording(night.name, night.person, night.channels, night.x[:, : epochs * 3000], night.y[:epochs])
        share = 960 / min(epochs, len(night.y))
        j = load_judge(study.models / "judge_0.pt")
        rows["reader"] = clock(lambda: j.answers(part, part.channels, "cpu"), 1) * share
        size = lambda n: sum(p.numel() for p in n.parameters())
        out["weights"] = {
            "card (whole numbers)": int(np.count_nonzero(c.points) + np.count_nonzero(c.near) + c.edges.size),
            "reader": size(j),
        }
        if study.bc:
            from .braincodes import BrainCodes, Tuned

            with torch.no_grad():
                bc = BrainCodes(study.data / "braincodes", "cpu")
                m = Tuned(bc, HEAD).eval()
                few = min(20, epochs)
                y = torch.from_numpy(part.volts(HEAD))[:, : few * 3000]
                rows["BrainCodes"] = (
                    clock(lambda: training.along(m.night, m.averages(bc.codes(y, HEAD), HEAD)), 1) * 960 / few
                )
            out["weights"]["BrainCodes"] = size(m)
        out["kilobytes of the card"] = round((study.out / "cards" / "full.json").stat().st_size / 1000, 1)
    finally:
        torch.set_num_threads(before)
    return out
