"""Two other questions, answered with the same ruler: how badly a newborn's brain is affected, and whether somebody is
doing sums in the head.

Both sets are small, so everything is judged on people who were not used for learning, and every setting is chosen
inside the learning part.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import card, ruler, sheet
from .machine import cpus, memory_gb, pool
from .sheet import Value
from .signals import Recording

# ---- newborns: grades of the background activity, one per hour ----
# as the makers of the dataset suggest
PAIRS = (("F4", "C4"), ("C4", "O2"), ("F3", "C3"), ("C3", "O1"), ("T4", "C4"), ("C4", "Cz"), ("Cz", "C3"), ("C3", "T3"))
GRADES = ("1", "2", "3", "4")
STATS = tuple(sheet.STATS)


def newborn_sheet(r: Recording) -> np.ndarray:
    """(measures, 3): the usual epoch of this hour; the average, largest and smallest reading, averaged over eight pairs
    of electrodes.
    """
    v = dict(zip(r.channels, r.volts()))
    n = r.x.shape[1] // 3000
    m = np.stack([sheet._in_parts(ruler.brain, ruler.windows(v[a] - v[b])) for a, b in PAIRS])
    m = sheet.by_epoch(m, n)
    # every window counts: a flat signal is what the lowest grade is about
    return np.median(sheet.three(m, np.ones(m.shape[:3], bool)), 0)


def newborn_lines(absolute: bool) -> list[Value]:
    return [Value("front", m, s) for m in ruler.BRAIN for s in STATS if absolute or m not in ruler.SCALES]


def _pick(table: np.ndarray, lines: list[Value]) -> np.ndarray:
    names = list(ruler.BRAIN)
    return np.stack([table[:, names.index(v.measure), STATS.index(v.stat)] for v in lines], 1)


def folds(people: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """A fold for every recording; all recordings of a person are in the same fold."""
    who = np.unique(people)
    at = dict(zip(who, rng.permutation(len(who)) % k))
    return np.array([at[p] for p in people])


def _card(x, y, lines, answers, keep, smooth, seed=0) -> card.Card:
    return card.fit(
        [v[None] for v in x],
        [np.array([v]) for v in y],
        lines,
        answers,
        keep=keep,
        smooth=smooth,
        reach=0,
        steps_=200,
        batch=len(x),
        seed=seed,
    )


def _use(c: card.Card, x: np.ndarray, lines: list[Value]) -> tuple[np.ndarray, np.ndarray]:
    v = x[:, [lines.index(line) for line in c.lines]]
    return np.array([c.totals(row[None])[0].argmax() for row in v]), np.array([c.lead(row[None])[0] for row in v])


def _logistic(x, y, c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000)).fit(x, y)


def _balanced(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))


STRENGTHS, CARDS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0), tuple((k, s) for k in (10, 20, 40) for s in (0.1, 0.3, 1.0))


def one_fold(job: dict) -> dict:
    """Learns on all folds but one. The setting comes from a second division of the learning part, again by person."""
    import torch

    torch.set_num_threads(1)
    x, y, people, test, seed = job["x"], job["y"], job["people"], job["test"], job["seed"]
    train = ~test
    parts = min(5, len(np.unique(people[train])))
    inner = folds(people[train], parts, np.random.default_rng(seed))
    options = CARDS if job["lines"] else STRENGTHS

    def answer(a, b, option):
        if job["lines"]:
            return _use(_card(x[a], y[a], job["lines"], GRADES, *option), x[b], job["lines"])
        return _logistic(x[a], y[a], option).predict(x[b]), None

    at = np.flatnonzero(train)
    marks = []
    for option in options:
        p = np.zeros(len(at), int)
        for k in range(parts):
            p[inner == k] = answer(at[inner != k], at[inner == k], option)[0]
        marks.append(_balanced(y[at], p))
    best = options[int(np.argmax(marks))]
    p, lead = answer(at, np.flatnonzero(test), best)
    return dict(name=job["name"], test=np.flatnonzero(test), answers=p, lead=lead, seed=seed, setting=best)


def run(jobs: list[dict], workers: int | None = None) -> list[dict]:
    if len(jobs) < 3:
        return [one_fold(j) for j in jobs]
    with pool(workers or min(cpus(), int(memory_gb() / 2))) as p:  # every process loads PyTorch, which takes memory
        return list(p.map(one_fold, jobs))


def cross(
    inputs: dict[str, tuple[np.ndarray, list[Value] | None]],
    y: np.ndarray,
    people: np.ndarray,
    k: int = 10,
    repeats: int = 3,
) -> dict[str, dict[str, np.ndarray]]:
    """Every person is tested once per repeat.

    Returns answers (repeats, recordings), and for cards also the guaranteed lead.
    """
    jobs, k = [], min(k, len(np.unique(people)))
    for seed in range(repeats):
        f = folds(people, k, np.random.default_rng(100 + seed))
        jobs += [
            dict(name=n, x=x, y=y, people=people, lines=lines, test=f == i, seed=seed)
            for n, (x, lines) in inputs.items()
            for i in range(k)
        ]
    out = {
        n: dict(answers=np.zeros((repeats, len(y)), int), lead=np.zeros((repeats, len(y)), np.int64)) for n in inputs
    }
    for r in run(jobs):
        out[r["name"]]["answers"][r["seed"], r["test"]] = r["answers"]
        if r["lead"] is not None:
            out[r["name"]]["lead"][r["seed"], r["test"]] = r["lead"]
    return out


def newborns(folder: Path, out: Path, braincodes=None) -> None:
    """Grades from the ruler with and without microvolts, from a points card, and from BrainCodes (alone, and with the
    loudness added back).
    """
    import torch

    if (out / "newborn.npz").exists():
        return
    files = sorted((folder / "newborn" / "signals").glob("*.npz"))
    rec = [Recording.load(f) for f in files]
    y, people = np.array([int(r.y[0]) for r in rec]), np.array([r.person for r in rec])
    table = np.stack([newborn_sheet(r) for r in rec])
    with_, without = newborn_lines(True), newborn_lines(False)
    inputs = {
        "ruler": (np.log(np.abs(_pick(table, with_)) + 0.5), None),
        "ruler without microvolts": (np.log(np.abs(_pick(table, without)) + 0.5), None),
        "points card": (_pick(table, with_), with_),
    }
    if braincodes:
        codes, loud = [], []
        for r in rec:
            v = torch.from_numpy(r.volts())
            codes.append(braincodes.epochs(v.to(braincodes.device), r.channels).mean(0).flatten().cpu().numpy())
            cut = v[:, : v.shape[1] // 3000 * 3000].view(len(v), -1, 3000)
            loud.append(cut.std(-1).add(0.1).log().median(1).values.numpy())
        inputs |= {
            "BrainCodes": (np.stack(codes), None),
            "BrainCodes and loudness": (np.concatenate([codes, loud], 1), None),
        }
    got = cross(inputs, y, people)
    np.savez(out / "newborn.npz", y=y, people=people, **{f"{n}/{k}": v for n, d in got.items() for k, v in d.items()})
    # the card to look at; the scores above come from cards that never saw the tested babies
    final = _card(_pick(table, with_), y, with_, GRADES, 20, 0.3)
    final.save(out.parent / "cards" / "newborn.json")


# ---- mental arithmetic, one of the tests in the BrainCodes paper ----
def arithmetic(folder: Path, out: Path, braincodes=None) -> None:
    """Five-second windows, as published: people 1-28 to learn, 29-32 for the setting, 33-36 to test.

    And, because four people are few, the same with every person tested once.
    """
    import torch

    if (out / "arithmetic.npz").exists():
        return
    files = sorted((folder / "eegmat" / "signals").glob("*.npz"))
    X, H, y, people = [], [], [], []
    for f in files:
        r = Recording.load(f)
        v, n = r.volts(), r.x.shape[1] // 500
        w = np.lib.stride_tricks.sliding_window_view(v[:, : n * 500].reshape(len(v), n, 500), 200, axis=-1)[:, :, ::100]
        m = ruler.brain(w)  # (channels, windows, 4, measures)
        X.append(np.stack([m.mean(2), m.max(2), m.min(2)], -1).transpose(1, 0, 2, 3).reshape(n, -1))
        if braincodes:
            H.append(
                braincodes.epochs(torch.from_numpy(v).to(braincodes.device), r.channels, 5).flatten(1).cpu().numpy()
            )
        y += [int(r.y[0])] * n
        people += [r.person] * n
    y, people = np.array(y), np.array(people)
    inputs = {"ruler": np.log(np.abs(np.concatenate(X)) + 0.5)} | ({"BrainCodes": np.concatenate(H)} if H else {})
    who = np.unique(people)
    number = np.searchsorted(who, people)
    learn, choose, test = (
        number < round(len(who) * 28 / 36),
        (number >= round(len(who) * 28 / 36)) & (number < round(len(who) * 32 / 36)),
        number >= round(len(who) * 32 / 36),
    )
    keep = dict(y=y, people=people, test=test)
    for n, x in inputs.items():
        marks = [_balanced(y[choose], _logistic(x[learn], y[learn], c).predict(x[choose])) for c in STRENGTHS]
        keep[f"{n}/published split"] = _logistic(x[learn], y[learn], STRENGTHS[int(np.argmax(marks))]).predict(x)
    for n, d in cross({n: (x, None) for n, x in inputs.items()}, y, people, k=9, repeats=1).items():
        keep[f"{n}/everybody"] = d["answers"][0]
    np.savez(out / "arithmetic.npz", **keep)
