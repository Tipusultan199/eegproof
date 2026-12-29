"""The demo page: one HTML file with a real excerpt in which the ruler, the points card and the checker run in the
browser.
"""

from __future__ import annotations

import base64
import json
import zlib
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import checker, prepare, ruler, sheet
from .checker import Card
from .signals import Recording
from .sources import STAGES

EPOCHS = 60  # half an hour


def pick(proven: dict[str, float], stages: dict[str, np.ndarray], margin: int) -> tuple[str, int, int]:
    """A rule instead of a choice: the test night whose share of proven answers is closest to the middle value of all
    test nights, and in it the half hour in which the rarest of the five stages is as frequent as possible. Returns
    name, first epoch, number of epochs.
    """
    middle = float(np.median(list(proven.values())))
    name = min(sorted(proven), key=lambda n: abs(proven[n] - middle))
    y = stages[name]
    n = max(1, min(EPOCHS, len(y) - 2 * margin))
    starts = range(margin, max(margin + 1, len(y) - n - margin + 1))
    return name, max(starts, key=lambda a: min(int((y[a : a + n] == k).sum()) for k in range(5))), n


def clip(data: Path, out: Path, names: list[str], y: list[np.ndarray], proven: list[np.ndarray]) -> None:
    """Writes the excerpt with everything that the page needs: signals, card, and what is usual in this night."""
    card = Card.load(out / "cards" / "full.json")
    name, first, n = pick({k: float(v.mean()) for k, v in zip(names, proven)}, dict(zip(names, y)), card.reach)
    r = Recording.load(data / "challenge" / "signals" / f"{name}.npz")
    night, _, _ = prepare.sheets(data, "challenge", [name])
    base = {p: sheet.usual(t, p) for p, t in night[0].items() if p in sheet.PLACES}
    a, b = first - card.reach, first + n + card.reach
    a, b = max(a, 0), min(b, len(r.y))
    x = r.x[:, a * 3000 : b * 3000]
    v = sheet.values(sheet.measure(x.astype(np.float32) * 0.1, r.channels), card.lines, base)
    with np.load(out / "raw" / "answers" / "reader 0" / "boston.npz") as z:
        reader = z[name][a:b].argmax(1)
    np.savez_compressed(
        out / "demo_clip.npz",
        x=x,
        y=r.y[a:b],
        channels=np.array(r.channels),
        name=np.array(name),
        first=np.array(first - a),
        epochs=np.array(n),
        clock=np.array(a),
        reader=reader,
        readings=v,
        points=card.totals(v),
        lead=card.lead(v),
        known=card.known(v, sheet.nightly(night[0], card.known.night)),
        card=np.array(json.dumps(card.dump())),
        **{f"usual/{p}": u for p, u in base.items()},
    )


def _packed(x: np.ndarray) -> str:
    """Differences between neighbouring samples need less space; the browser adds them up again."""
    d = np.diff(x.astype(np.int32), axis=1, prepend=0)
    d = np.where(d > 32767, d - 65536, np.where(d < -32768, d + 65536, d)).astype("<i2")
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return base64.b64encode(c.compress(d.tobytes()) + c.flush()).decode()


def build(source: Path, where: Path, note: str = "") -> dict:
    with np.load(source) as z:
        d = {k: z[k] for k in z.files}
    card = json.loads(str(d["card"]))
    lines = [checker.Value(*v) for v in card["lines"]]
    info = dict(
        signals=_packed(d["x"]),
        samples=int(d["x"].shape[1]),
        channels=d["channels"].tolist(),
        stages=STAGES,
        expert=d["y"].tolist(),
        reader=d["reader"].tolist(),
        first=int(d["first"]),
        epochs=int(d["epochs"]),
        clock=int(d["clock"]),
        name=str(d["name"]),
        card=card,
        texts=[str(v) for v in lines],
        units=[v.unit for v in lines],
        scales=[v.scale for v in lines],
        meaning=ruler.MEANING,
        usual={k[6:]: [float(f"{u:.7g}") for u in v] for k, v in d.items() if k.startswith("usual/")},
        places={k: list(v) for k, v in sheet.PLACES.items()},
        measures={k: list(v) for k, v in sheet.MEASURES.items()},
        reading=checker.READING,
        amplifier=checker.AMPLIFIER,
        silent=sheet.SILENT,
        loud=sorted(ruler.SCALES),
        note=note,
        truth=dict(
            readings=[[float(f"{u:.6g}") for u in row] for row in d["readings"]],
            points=d["points"].tolist(),
            lead=d["lead"].tolist(),
            known=d["known"].tolist(),
        ),
    )
    page = files("eegproof").joinpath("page.html").read_text(encoding="utf-8")
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_text(
        page.replace("/*DATA*/", "const D = " + json.dumps(info, separators=(",", ":")).replace("</", "<\\/") + ";"),
        encoding="utf-8",
        newline="\n",
    )
    return dict(
        page=str(where), megabytes=round(where.stat().st_size / 1e6, 2), epochs=info["epochs"], recording=info["name"]
    )
