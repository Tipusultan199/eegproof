"""Figures and RESULTS.md, written from the stored answers so that no number is ever copied by hand."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

from . import checker, demo
from .checker import Card
from .evaluate import MAIN, Evaluation
from .evidence import SPINDLE
from .sources import SOURCES, STAGES
from .stats import NAMES
from .study import TESTS
from .tamper import DISTURBANCES

INK, MUTED, GRID, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
COLOR = {"card": BLUE, "BrainCodes": ORANGE, "reader": AQUA, "BrainCodes, frozen": PALE}
NAME = {
    "card": "EEGProof card",
    "BrainCodes": "BrainCodes, trained further",
    "BrainCodes, frozen": "BrainCodes, frozen",
    "reader": "EEGProof reader, trained further",
    "reader, frozen": "EEGProof reader, frozen",
    "card, guarantee alone": "EEGProof card, guarantee alone",
    "card, no microvolts": "EEGProof card without microvolts",
    "card, head only": "EEGProof card with brain channels only",
    "reader, head only": "EEGProof reader with brain channels only",
}


def _style() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (f for f in ("Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans") if f in installed),
        "sans-serif",
    )
    strong = "semibold" if font in ("Segoe UI", "Helvetica Neue") else "bold"
    plt.rcParams.update(
        {
            "figure.titleweight": strong,
            "font.family": font,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titlesize": 10.5,
            "axes.titleweight": strong,
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "savefig.dpi": 200,
            "figure.facecolor": "white",
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
        }
    )


def _figure(width: float, height: float, title: str, subtitle: str, handles: list | None = None):
    """An empty figure with a band on top for the title, the subtitle and, if given, one legend row."""
    band = 0.78 if handles else 0.55  # inches
    whole = height + band
    fig = plt.figure(figsize=(width, whole), layout="constrained")
    fig.get_layout_engine().set(rect=(0.012, 0.02, 0.976, 1 - band / whole - 0.03), w_pad=0.05, h_pad=0.04)
    left = 0.14 / width
    fig.text(left, 1 - 0.12 / whole, title, fontsize=13, fontweight=plt.rcParams["figure.titleweight"], va="top")
    fig.text(left, 1 - 0.38 / whole, subtitle, fontsize=9.5, color=MUTED, va="top")
    if handles:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(left, 1 - 0.56 / whole),
            ncols=len(handles),
            borderaxespad=0,
            borderpad=0,
            handlelength=1.6,
            columnspacing=1.8,
        )
    return fig


def _key(color: str, label: str, marker: str = "o", line: str = "", face: str | None = None) -> Line2D:
    return Line2D(
        [],
        [],
        color=color,
        label=label,
        marker=marker,
        ls=line,
        lw=2,
        ms=11 if marker == "|" else 8,
        mec="white" if face is None and marker != "|" else color,
        mfc=face or color,
        mew=2.5 if marker == "|" else 1.5,
    )


def _percent(ax, axis: str = "y") -> None:
    getattr(ax, f"{axis}axis").set_major_formatter(lambda v, _: f"{round(100 * v, 2):g}%")


def _save(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def _rows(ax, names: list[str]) -> None:
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.grid(False, axis="y")


def fig_accuracy(s: dict, folder: Path) -> None:
    tests, systems = s["scores"], [
        k
        for k in ("card", "BrainCodes", "reader", "BrainCodes, frozen")
        if any(k in t["systems"] for t in s["scores"].values())
    ]
    short = {
        "card": "EEGProof card",
        "BrainCodes": "BrainCodes, trained further",
        "reader": "EEGProof reader, trained further",
        "BrainCodes, frozen": "BrainCodes, frozen",
    }
    fig = _figure(
        8.4,
        0.55 * len(tests) + 0.6,
        "How well do the answers agree with the experts?",
        "Cohen's kappa for five sleep stages; lines are 95% intervals over people. Everything was learned in Boston.",
        [_key(COLOR[k], short[k]) for k in systems],
    )
    ax = fig.add_subplot()
    for i, t in enumerate(tests.values()):
        for j, k in enumerate(systems):
            v = t["systems"].get(k)
            if v:
                y = i + 0.17 * (j - (len(systems) - 1) / 2)
                ax.plot(v["kappa"]["interval"], [y, y], color=COLOR[k], lw=2, alpha=0.5)
                ax.plot(v["kappa"]["value"], y, "o", ms=8, color=COLOR[k], mec="white", mew=1.2)
    _rows(ax, [f"{t['title']}\n{t['people']} {'person' if t['people'] == 1 else 'people'}" for t in tests.values()])
    for i in range(1, len(tests)):
        ax.axhline(i - 0.5, color=GRID, lw=0.8)
    _save(fig, folder, "accuracy")


def fig_proven(s: dict, folder: Path) -> None:
    p = s["proven"]
    fig = _figure(
        8.4,
        0.5 * len(p) + 0.6,
        "How often is a proven answer right?",
        "Share of answers that agree with the expert; lines are 95% intervals over people",
        [_key(BLUE, "proven"), _key(BLUE, "not proven", face="white"), _key(PALE, "all answers", "|")],
    )
    ax = fig.add_subplot()
    for i, v in enumerate(p.values()):
        for k, face in (("proven answers right", BLUE), ("other answers right", "white")):
            if v[k]["value"] is not None and None not in v[k]["interval"]:
                ax.plot(v[k]["interval"], [i, i], color=BLUE, lw=2, alpha=0.45, zorder=1)
                ax.plot(
                    v[k]["value"], i, "o", ms=9, color=BLUE, mfc=face, mec="white" if face == BLUE else BLUE, mew=1.5
                )
        ax.plot(v["all answers right"]["value"], i, "|", ms=13, mew=2.5, color=PALE)
        ax.annotate(
            f"{100 * v['proven']['value']:.0f}% proven",
            (1.01, i),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=9.5,
        )
    _rows(ax, [TESTS[k].title for k in p])
    _percent(ax, "x")
    _save(fig, folder, "proven")


def fig_disturbed(s: dict, folder: Path) -> None:
    tests = s["attacks"]["disturbed"]
    if not tests:
        return
    key = "hague" if "hague" in tests else next(iter(tests))
    d = tests[key]
    systems = [k for k in ("card", "BrainCodes", "reader") if k in d["none"]]
    fig = _figure(
        9.6,
        0.42 * len(d) + 0.8,
        "When the recording goes wrong",
        f"{TESTS[key].title}. Networks count as sure above the line that lets through as many undisturbed answers as"
        " the card proves",
        [
            _key(
                COLOR[k],
                {"card": "EEGProof card: proven", "BrainCodes": "BrainCodes: sure", "reader": "EEGProof reader: sure"}[
                    k
                ],
            )
            for k in systems
        ],
    )
    axes = fig.subplots(1, 2, sharey=True)
    for ax, what, title in zip(
        axes, ("sure and right", "sure"), ("Right, among the answers it stands for", "How many answers it stands for")
    ):
        for i, v in enumerate(d.values()):
            for j, k in enumerate(systems):
                q, y = v[k][what], i + 0.2 * (j - (len(systems) - 1) / 2)
                if q["value"] is not None:
                    if None not in q["interval"]:
                        ax.plot(q["interval"], [y, y], color=COLOR[k], lw=2, alpha=0.45)
                    ax.plot(q["value"], y, "o", ms=7.5, color=COLOR[k], mec="white", mew=1.2)
        for i in range(1, len(d)):
            ax.axhline(i - 0.5, color=GRID, lw=0.8)
        _rows(ax, ["undisturbed", *map(_how, list(d)[1:])])
        ax.set_title(title)
        _percent(ax, "x")
    _save(fig, folder, "disturbed")


def _how(name: str) -> str:
    return name.replace(" %", "%").replace(" uV", " µV")


def fig_curve(s: dict, folder: Path) -> None:
    if not s["curve"]:
        return
    looks = {
        "card": (BLUE, "-", "EEGProof card"),
        "card taught by the reader": (BLUE, (0, (3, 2)), "card taught by the reader"),
        "reader": (AQUA, "-", "EEGProof reader, trained further"),
        "BrainCodes, frozen": (PALE, "-", "BrainCodes, frozen"),
    }
    fig = _figure(
        8.8,
        3.1,
        "How many labelled nights are needed?",
        "Cohen's kappa; bands are 95% intervals over people",
        [_key(c, n, "o" if d == "-" else "", d) for c, d, n in looks.values()],
    )
    axes = fig.subplots(1, len(s["curve"]), sharey=True, squeeze=False)[0]
    for ax, (test, rows) in zip(axes, s["curve"].items()):
        for k, (color, dash, _) in looks.items():
            if k in rows:
                n = sorted(int(v) for v in rows[k])
                v = [rows[k][str(q)] for q in n]
                if dash == "-":
                    ax.fill_between(
                        n, [q["interval"][0] for q in v], [q["interval"][1] for q in v], color=color, alpha=0.12, lw=0
                    )
                ax.plot(n, [q["value"] for q in v], color=color, ls=dash, marker="o", ms=6, mec="white", mew=1)
        ax.set(xscale="log", title=TESTS[test].title, xlabel="labelled nights for learning")
        n = sorted({int(q) for r in rows.values() for q in r})
        ax.set_xticks(n, n)
        ax.minorticks_off()
    _save(fig, folder, "nights")


def fig_more(s: dict, folder: Path) -> None:
    """Three further questions."""
    panels = []
    if s["evidence"]:
        v = s["evidence"]["one expert"]
        panels.append(
            (
                "Points at a marked spindle",
                [
                    ("the card's proof", v["card"], BLUE),
                    ("the reader, hiding each place", v["reader"], AQUA),
                    ("a place at random", v["chance"], PALE),
                ],
                f"{v['epochs']} epochs whose proof\nnames a spindle",
            )
        )
    if s["newborns"]:
        v = s["newborns"]["systems"]
        rows = [
            ("ruler", BLUE, "ruler"),
            ("ruler without microvolts", PALE, "ruler, no microvolts"),
            ("BrainCodes", ORANGE, "BrainCodes, frozen"),
            ("BrainCodes and loudness", PALE, "BrainCodes + loudness"),
        ]
        panels.append(
            (
                "Newborns: grade 1 to 4",
                [(n, v[k]["balanced"], c) for k, c, n in rows if k in v],
                f"balanced accuracy, {s['newborns']['babies']} babies\n(guessing: 25%)",
            )
        )
    if s["arithmetic"]:
        v = s["arithmetic"]["everybody"]
        panels.append(
            (
                "Mental arithmetic or rest?",
                [
                    (n, v[k], c)
                    for k, n, c in (("ruler", "ruler", BLUE), ("BrainCodes", "BrainCodes, frozen", ORANGE))
                    if k in v
                ],
                f"balanced accuracy, {s['arithmetic']['people']} people\n(guessing: 50%)",
            )
        )
    if not panels:
        return
    fig = _figure(
        3.9 * len(panels),
        2.5,
        "Further questions",
        "Everything was judged on people who were not used for learning; lines are 95% intervals over people",
    )
    for ax, (title, rows, note) in zip(fig.subplots(1, len(panels), squeeze=False)[0], panels):
        for i, (_, v, c) in enumerate(rows):
            ax.barh(i, v["value"], height=0.55, color=c)
            if None not in v["interval"]:
                ax.plot(v["interval"], [i, i], color=INK, lw=1.2)
            ax.annotate(
                f"{100 * v['value']:.0f}%",
                (1.03, i),
                xycoords=("axes fraction", "data"),
                va="center",
                fontsize=9.5,
                fontweight=plt.rcParams["figure.titleweight"],
            )
        _rows(ax, [r[0] for r in rows])
        ax.set(title=title, xlabel=note, xlim=(0, 1), xticks=[0, 0.5, 1])
        _percent(ax, "x")
    _save(fig, folder, "more")


def fig_example(out: Path, folder: Path) -> None:
    """One answer and its proof, from the excerpt of the demo page: the first proven N2 epoch in which a spindle line is
    among the strongest reasons.
    """
    if not (out / "demo_clip.npz").exists():
        return
    with np.load(out / "demo_clip.npz") as z:
        d = {k: z[k] for k in z.files}
    card, v, channels = Card.of(json.loads(str(d["card"]))), d["readings"], d["channels"].tolist()
    inside = range(int(d["first"]), int(d["first"] + d["epochs"]))
    good = (d["lead"] > 0) & d["known"]
    proven = [e for e in inside if good[e]]
    n2 = [e for e in proven if card.answers[d["points"][e].argmax()] == "N2"]
    spindles = [
        e
        for e in n2
        if any(w["measure"] in SPINDLE for w in checker.reasons(v, e, card, 5)["lines"] if w["points"] > 0)
    ]
    e = next(iter(spindles or n2 or proven or inside))
    why = checker.reasons(v, e, card, 7)
    fig = _figure(
        9.6,
        3.9,
        f"One answer and its proof: {why['answer']}, {'proven' if good[e] else 'not proven'}",
        "30 seconds of a night that nothing was learned from. Expert:"
        f" {STAGES[d['y'][e]] if d['y'][e] >= 0 else 'no label'}",
    )
    a, b = fig.subplots(1, 2, width_ratios=[1.25, 1])
    x = d["x"][:, e * 3000 : (e + 1) * 3000] * 0.1
    for i, (c, row) in enumerate(zip(channels, x)):
        a.plot(
            np.arange(3000) / 100,
            -i * 110 + np.clip(row, -90, 90) * (1.5 if c == "chin" else 1),
            color="#30343b",
            lw=0.55,
        )
    a.set_yticks([-110 * i for i in range(len(channels))], [{"E1": "eye"}.get(c, c) for c in channels])
    a.set(xlim=(0, 30), ylim=(-110 * len(channels) + 45, 85), xlabel="seconds")
    a.plot([30.5, 30.5], [-50, 50], color=INK, lw=2, clip_on=False)
    a.annotate("100 µV", (30.8, 0), ha="left", va="center", fontsize=8.5, rotation=90, annotation_clip=False)
    a.grid(False, axis="y")
    rows = why["lines"]
    for i, w in enumerate(rows):
        b.barh(i, w["points"], height=0.55, color=BLUE if w["points"] > 0 else PALE)
    b.set_yticks(
        range(len(rows)), [f"{w['line']}\n{w['reading']:.3g} {w['unit']}" for w in rows], fontsize=8.5, color=INK
    )
    b.set_ylim(len(rows) - 0.4, -0.6)
    b.axvline(0, color=AXIS, lw=0.8)
    b.set(
        title=f"Points for {why['answer']} against {why['instead_of']}",
        xlabel=f"altogether {why['lead']:+.0f} points, in the worst case still {d['lead'][e] / 100:+.0f}",
    )
    b.grid(False, axis="y")
    _save(fig, folder, "example")


# ---- tables ----
def _n(v: dict | None, digits: int = 3) -> str:
    if not v or v["value"] is None:
        return ""
    lo, hi = v["interval"]
    return f"{v['value']:.{digits}f}" + (f" ({lo:.{digits}f} to {hi:.{digits}f})" if lo is not None else "")


def _pc(v: dict | None, empty: str = "") -> str:
    if not v or v["value"] is None:
        return empty
    lo, hi = v["interval"]
    return f"{100 * v['value']:.1f}%" + (f" ({100 * lo:.1f} to {100 * hi:.1f})" if lo is not None else "")


def _d(v: dict | None, scale: float = 1, digits: int = 3) -> str:
    if not v or v["value"] is None:
        return ""
    lo, hi = v["interval"]
    return f"{scale * v['value']:+.{digits}f}" + (
        f" ({scale * lo:+.{digits}f} to {scale * hi:+.{digits}f})" if lo is not None else ""
    )


def _p(v: float) -> str:
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(map(str, r)) + " |" for r in rows),
        "",
    ]


def tables(s: dict) -> str:
    n, scores, proven = s["nights"], s["scores"], s["proven"]
    t = ["# Results", "", "Made by `eegproof report` from the stored answers; no number here was typed by hand.", ""]
    t += [
        (
            f"Learned from {n['train']} labelled nights and {n['unlabelled']} nights without labels from Boston;"
            f" settings chosen on {n['check']} other nights. All tests are on people that nothing was learned from."
            " Intervals: 95% over people (10,000 random samples of people)."
        ),
        "",
    ]
    t += [
        "## 1. How good are the answers?",
        "",
        "Cohen's kappa for five sleep stages. With several trained copies: the average of the copies.",
        "",
    ]
    systems = [k for k in MAIN if any(k in v["systems"] for v in scores.values())]
    t += _table(
        ["Test", "People", "Nights", "Epochs", *(NAME[k] for k in systems)],
        [
            [
                v["title"],
                v["people"],
                v["recordings"],
                f"{v['epochs']:,}",
                *(_n(v["systems"].get(k, {}).get("kappa")) for k in systems),
            ]
            for v in scores.values()
        ],
    )
    if any(v["silent"] for v in scores.values()):
        t += [
            "Epochs in which no electrode on the head recorded anything are not scored, for any system: "
            + ", ".join(f"{v['silent']:,} in {v['title']}" for v in scores.values() if v["silent"])
            + ".",
            "",
        ]
    if s["missing"]:
        t += [
            (
                "**Not in these results**, because the recordings could not be fetched completely:"
                f" {'; '.join(s['missing'])}. Starting the study again adds what is missing."
            ),
            "",
        ]
    if s["left_out"]:
        t += [f"Recordings that could not be read and are missing in all numbers: {'; '.join(s['left_out'])}.", ""]
    found = [
        f"{name} (moved by {q['epochs']:+d} epochs: {q['kappa there']:.2f} instead of {q['kappa here']:.2f})"
        for v in s["moved"].values()
        for name, q in v["better_elsewhere"].items()
    ]
    t += [
        (
            "Do the labels start at the same time as the recordings? To test this, the answers of the card and of the"
            f" reader were moved along the labels. In {len(found)} of"
            f" {sum(v['recordings'] for v in s['moved'].values())} recordings both fit well at the same other place"
            f" (kappa 0.4 or more, and at least 0.05 better){': ' + '; '.join(found) if found else ''}."
        ),
        "",
    ]
    t += ["<details><summary>Accuracy, average F1 and balanced accuracy</summary>", ""]
    for what in (NAMES[0], NAMES[2], NAMES[3]):
        t += [
            f"{what[0].upper()}{what[1:]}:",
            "",
            *_table(
                ["Test", *(NAME[k] for k in systems)],
                [[v["title"], *(_pc(v["systems"].get(k, {}).get(what)) for k in systems)] for v in scores.values()],
            ),
        ]
    t += [
        "F1 of each stage:",
        "",
        *_table(
            ["Test", "System", *STAGES],
            [
                [v["title"], NAME[k], *(f"{100 * q:.0f}%" for q in v["systems"][k]["F1 of each stage"].values())]
                for v in scores.values()
                for k in systems
                if k in v["systems"]
            ],
        ),
        "</details>",
        "",
    ]
    heads = {
        "main": "Main comparisons",
        "brain channels only": "The same input for both: brain channels only",
        "microvolts": "What are microvolts worth?",
    }
    for k, rows in s["comparisons"].items():
        if rows:
            t += [
                f"### {heads[k]}",
                "",
                (
                    "Difference in kappa on the same people. p values are corrected for the number of comparisons in"
                    " Boston and The Hague (Holm)."
                ),
                "",
            ]
            t += _table(
                ["Comparison", "Difference", "p", "p corrected"],
                [
                    [
                        (
                            f"{TESTS[a.split(': ')[0]].title}:"
                            f" {' minus '.join(NAME[q] for q in a.split(': ')[1].split(' - '))}"
                        ),
                        _d(v),
                        _p(v["p"]),
                        _p(v["p corrected"]) if "p corrected" in v else "",
                    ]
                    for a, v in rows.items()
                ],
            )
    t += [
        "## 2. What is a proof worth?",
        "",
        (
            f"An answer is proven if it cannot change when every reading is off by {100 * checker.READING:g}% and the"
            f" amplifier by {100 * checker.AMPLIFIER:g}% at the same time (the guarantee), and if the recording is of a"
            " kind that the card knows."
        ),
        "",
    ]
    t += _table(
        ["Test", "Proven", "Proven answers right", "Other answers right", "Difference (points)", "All answers right"],
        [
            [
                TESTS[k].title,
                *(_pc(v[q], "none") for q in ("proven", "proven answers right", "other answers right")),
                _d(v["proven answers right - others"], 100, 1),
                _pc(v["all answers right"]),
            ]
            for k, v in proven.items()
        ],
    )
    t += [
        (
            "What does the question about usual recordings do? A new laboratory can also let the card get to know its"
            " recordings, without labels; here each half of the people was judged after the card had seen the other"
            " half."
        ),
        "",
    ]
    parts = (
        ("guarantee alone", lambda v: v["guarantee alone"]),
        ("proven", lambda v: dict(share=v["proven"], right=v["proven answers right"])),
        ("after getting to know the laboratory", lambda v: v["after getting to know the laboratory"]),
    )
    t += _table(
        ["Test", "Usual nights", *(f"{n[0].upper()}{n[1:]}: {q}" for n, _ in parts for q in ("share", "right"))],
        [
            [
                TESTS[k].title,
                f"{100 * v['usual nights']:.0f}%",
                *(_pc(get(v)[q], "none") for _, get in parts for q in ("share", "right")),
            ]
            for k, v in proven.items()
        ],
    )
    if any("reader with proof" in v for v in proven.values()):
        t += [
            (
                "The whole system: the reader answers, and the answer counts as proven when the card proves the same"
                " answer."
            ),
            "",
        ]
        t += _table(
            ["Test", "Proven", "Proven answers right", "Other answers right", "All answers right"],
            [
                [
                    TESTS[k].title,
                    *(
                        _pc(v["reader with proof"][q], "none")
                        for q in ("proven", "proven answers right", "other answers right", "all answers right")
                    ),
                ]
                for k, v in proven.items()
                if "reader with proof" in v
            ],
        )
    t += [
        (
            "Is a proof as good as a network's own confidence? For each network, the same number of answers that it is"
            " most sure of (this gives no guarantee)."
        ),
        "",
    ]
    boxes = [
        b
        for b in ("reader", "BrainCodes")
        if any(f"{b}, equally many answers it is most sure of, right" in v for v in proven.values())
    ]
    t += _table(
        [
            "Test",
            "Card: proven answers right",
            *(f"{NAME[b]}: most sure answers right" for b in boxes),
            *(f"card minus {b} (points)" for b in boxes),
        ],
        [
            [
                TESTS[k].title,
                _pc(v["proven answers right"]),
                *(_pc(v.get(f"{b}, equally many answers it is most sure of, right")) for b in boxes),
                *(_d(v.get(f"proven answers right - {b}'s"), 100, 1) for b in boxes),
            ]
            for k, v in proven.items()
        ],
    )
    t += [
        "Share of proven answers for each stage that the card gives:",
        "",
        *_table(
            ["Test", *STAGES],
            [
                [TESTS[k].title, *(f"{100 * q:.0f}%" for q in v["proven, for each answer"].values())]
                for k, v in proven.items()
            ],
        ),
    ]
    experts = {k: v["experts"] for k, v in proven.items() if "experts" in v}
    if experts:
        t += [
            "### Five experts scored the same nights",
            "",
            "Do experts agree with each other more often where the answer is proven?",
            "",
        ]
        t += _table(
            ["Test", "Who", "All answers", "Proven", "Not proven"],
            [
                [TESTS[k].title, who, *(_pc(v[f"{key}, {q}"]) for q in ("all answers", "proven", "others"))]
                for k, v in experts.items()
                for who, key in (
                    ("two experts with each other", "two experts agree"),
                    ("the card with an expert", "card agrees with an expert"),
                )
            ],
        )
    a = s["attacks"]
    w = a["within the limits"]["all"]
    t += [
        "## 3. Does the guarantee hold?",
        "",
        (
            "An attacker who knows the card moves every reading within the limits to the worst side, for 21 amplifier"
            f" errors, and adds random errors ({w['recordings']} recordings)."
        ),
        "",
    ]
    t += _table(
        ["", "Answers", "Changed by the attacker"],
        [
            ["With the guarantee", f"{w['proven']:,}", f"**{w['proven_changed']:,}**"],
            [
                "Without",
                f"{w['others']:,}",
                f"{w['others_changed']:,} ({100 * w['others_changed'] / max(w['others'], 1):.0f}%)",
            ],
        ],
    )
    t += [
        "Forged sheets, checked against the recording:",
        "",
        *_table(
            ["What was forged", "Sheets", "Rejected"],
            [
                [
                    _how(k.replace("honest sheets", "nothing: honest sheets")),
                    f"{v['of']:,}",
                    f"{v['rejected']:,} ({100 * v['rejected'] / v['of']:.1f}%)",
                ]
                for k, v in a["forged sheets"].items()
                if v["of"]
            ],
        ),
    ]
    for test, d in a["disturbed"].items():
        t += [
            f"### Disturbed recordings: {TESTS[test].title}",
            "",
            (
                "Outside of its limits the guarantee says nothing, so this is a test and not a promise. *Sure*: proven"
                " for the card; for a network above the line that lets through as many undisturbed answers as the card"
                " proves."
            ),
            "",
        ]
        t += _table(
            ["Disturbance", "System", "All answers right", "Kappa", "Answers changed", "Sure", "Right among the sure"],
            [
                [
                    _how(f"{how}: {DISTURBANCES[how]}") if how in DISTURBANCES else "none",
                    NAME[k],
                    _pc(v["right"]),
                    _n(v["kappa"]),
                    _pc(v["changed"]),
                    _pc(v["sure"]),
                    _pc(v["sure and right"], "none"),
                ]
                for how, rows in d.items()
                for k, v in rows.items()
            ],
        )
        inside = [how for how in d if how.endswith(("20 % too low", "20 % too high"))]
        t += [
            (
                "Answers with a guarantee that changed when the amplifier was off by 20%:"
                f" {sum(d[h]['card']['changed although proven before'] for h in inside)}."
            ),
            "",
        ]
    e = s["evidence"]
    if e:
        t += [
            "## 4. Does the proof point at the right place?",
            "",
            (
                "Eight nights in which two experts marked every spindle in ten pieces of three minutes. When a spindle"
                " reading is among the six strongest reasons for N2, is there a marked spindle in the two seconds with"
                " the largest reading?"
            ),
            "",
        ]
        t += _table(
            ["Marked by", "Epochs", "The card's proof", "The reader (most important place)", "A place at random"],
            [
                [k, e[k]["epochs"], _pc(e[k]["card"]), _pc(e[k]["reader"]), _pc(e[k]["chance"])]
                for k in ("one expert", "both experts")
            ],
        )
        t += [
            "Finding all marked places (area under the curve, 0.5 is guessing): "
            + ", ".join(f"{k} {v:.2f}" for k, v in e["area under the curve"].items())
            + f". The second expert marked {100 * (e['experts']['second_marks_what_first_marks'] or 0):.0f}% of the"
            " places that the first one marked.",
            "",
        ]
    b = s["newborns"]
    if b:
        t += [
            "## 5. The same ruler for other questions",
            "",
            "### Newborns: how badly is the brain affected?",
            "",
            (
                f"{b['hours']} hours of {b['babies']} babies, four grades, cross-validation over babies. The babies had"
                " never been looked at before this run."
            ),
            "",
        ]
        t += _table(
            ["Input", "Balanced accuracy", "Accuracy", "At most one grade off"],
            [
                [k, _pc(v["balanced"]), _pc(v["right"]), f"{100 * v['one_grade_off_or_less']:.1f}%"]
                for k, v in b["systems"].items()
            ],
        )
        t += _table(
            ["Difference in balanced accuracy (points)", "", "p"],
            [[k, _d(v, 100, 1), _p(v["p"])] for k, v in b["differences in balanced accuracy"].items()],
        )
        c = b["points card"]
        t += [
            (
                f"The points card for newborns gives a guarantee for {100 * c['proven']:.0f}% of the hours;"
                f" {100 * (c['proven_right'] or 0):.0f}% of those are right, and {100 * (c['others_right'] or 0):.0f}%"
                " of the others."
            ),
            "",
        ]
    m = s["arithmetic"]
    if m:
        t += [
            "### Mental arithmetic, a test from the BrainCodes paper",
            "",
            (
                f"{m['windows']:,} windows of five seconds from {m['people']} people. The same classifier (logistic"
                " regression) for both. This dataset was already used while the ruler was designed."
            ),
            "",
        ]
        t += _table(
            ["Balanced accuracy", "Ruler", "BrainCodes, frozen", "Difference (points)"],
            [
                [n, _pc(m[k]["ruler"]), _pc(m[k].get("BrainCodes")), _d(m[k].get("ruler - BrainCodes"), 100, 1)]
                for k, n in (
                    ("published split", f"published split ({m['tested_as_published']} test people)"),
                    ("everybody", "every person tested once"),
                )
            ],
        )
        t += [
            (
                "The paper reports 74.3% with frozen weights and 77.2% after training all weights further on the"
                " published split."
            ),
            "",
        ]
    c = s["curve"]
    if c:
        t += ["## 6. How many labelled nights are needed?", "", "Cohen's kappa.", ""]
        for test, rows in c.items():
            counts = sorted({int(q) for r in rows.values() for q in r})
            t += [
                f"{TESTS[test].title}:",
                "",
                *_table(
                    ["Labelled nights", *map(str, counts)],
                    [
                        [
                            {"card taught by the reader": "EEGProof card taught by the reader"}.get(k, NAME.get(k, k)),
                            *(_n(r.get(str(q))) for q in counts),
                        ]
                        for k, r in rows.items()
                    ],
                ),
            ]
    v = s["speed"]
    if v:
        t += [
            "## 7. Speed and size",
            "",
            f"One core of an {v['processor']}, one night of eight hours.",
            "",
            *_table(["", "Seconds"], [[k, f"{q:.1f}"] for k, q in v["seconds for eight hours"].items()]),
            *_table(["", "Numbers"], [[k, f"{q:,}"] for k, q in v["weights"].items()]),
            f"The card is a file of {v['kilobytes of the card']} kB.",
            "",
        ]
    t += [
        "## The points cards",
        "",
        *_table(
            ["Card", "Learned from", "Smoothness", "Lines", "Kappa on validation nights", "Fingerprint"],
            [
                [
                    k,
                    {"experts": "the experts' labels", "reader": "the reader's opinion"}[q["teacher"]],
                    q["smooth"],
                    q["lines"],
                    f"{q['validation_kappa']:.3f}",
                    f"`{q['name']}`",
                ]
                for k, q in s["choices"].items()
            ],
        ),
    ]
    computer = dict(s["machine"] or {})
    if computer.get("Code fingerprint") != s["version"]:
        computer["Code fingerprint of the labels, tables and figures"] = s["version"]
    t += ["## The computer", "", *_table(["", ""], [[k, q] for k, q in computer.items()])]
    t += [
        "## The data",
        "",
        *_table(["Dataset", "License"], [[f"[{c.title}]({c.link})", c.licence] for c in SOURCES.values()]),
    ]
    return "\n".join(t)


def report(out: Path, folder: Path, version: str = "") -> dict:
    """``version``: fingerprint of the code that writes this report"""
    e = Evaluation(folder, out)
    s = json.loads(json.dumps(e.everything() | {"version": version}))
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    if not (out / "demo_clip.npz").exists() and (out / "raw" / "answers" / "reader 0" / "boston.npz").exists():
        demo.clip(folder, out, e.tests["boston"]["names"], e.tests["boston"]["y"], e.safe("boston"))
    _style()
    figures = out / "figures"
    for draw in (fig_accuracy, fig_proven, fig_disturbed, fig_curve, fig_more):
        draw(s, figures)
    fig_example(out, figures)
    (out / "RESULTS.md").write_text(tables(s), encoding="utf-8")
    for test, v in s["scores"].items():
        p = s["proven"][test]
        right = _pc(p["proven answers right"])
        print(
            f"  {v['title']}: card kappa {_n(v['systems']['card']['kappa'])}, {_pc(p['proven'])} proven"
            + (f", {right} of those right" if right else ""),
            flush=True,
        )
    return s


__all__ = ["report", "tables"]
