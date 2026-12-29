"""Scores and honest error bars.

People are the unit: all epochs of a person stay together when the uncertainty is worked out.
"""

from __future__ import annotations

import numpy as np


def table(y: np.ndarray, p: np.ndarray, k: int = 5) -> np.ndarray:
    """(k, k) counts: true answer in rows, given answer in columns. Epochs without a label (-1) do not count."""
    ok = (y >= 0) & (p >= 0)
    return np.bincount(k * y[ok].astype(int) + p[ok].astype(int), minlength=k * k).reshape(k, k).astype(float)


def scores(c: np.ndarray) -> np.ndarray:
    """(..., k, k) counts -> (..., 4): share right, Cohen's kappa, average F1 and average recall of the answers."""
    n = c.sum((-2, -1))
    right, rows, columns = np.trace(c, axis1=-2, axis2=-1), c.sum(-1), c.sum(-2)
    hits = np.diagonal(c, axis1=-2, axis2=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        accuracy, chance = right / n, (rows * columns).sum(-1) / n**2
        f1 = np.where(rows + columns > 0, 2 * hits / (rows + columns), np.nan)
        recall = np.where(rows > 0, hits / rows, np.nan)
        return np.stack([accuracy, (accuracy - chance) / (1 - chance), np.nanmean(f1, -1), np.nanmean(recall, -1)], -1)


NAMES = ("accuracy", "kappa", "F1", "balanced accuracy")


def each_answer(c: np.ndarray) -> np.ndarray:
    """F1 of every answer."""
    return 2 * np.diagonal(c) / np.maximum(c.sum(0) + c.sum(1), 1)


def draws(people: list[str], n: int = 10_000, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """How often each person is in each of n random samples of people (drawn with repetition)."""
    who = sorted(set(people))
    return who, np.random.default_rng(seed).multinomial(len(who), np.full(len(who), 1 / len(who)), n)


def summed(people: list[str], tables: np.ndarray) -> np.ndarray:
    """(recordings, ...) -> (persons, ...), in the order of ``draws``."""
    who = {p: i for i, p in enumerate(sorted(set(people)))}
    out = np.zeros((len(who), *tables.shape[1:]))
    np.add.at(out, [who[p] for p in people], tables)
    return out


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    return tuple(float(q) for q in np.quantile(v, [(1 - level) / 2, (1 + level) / 2])) if len(v) else (np.nan, np.nan)


def score(people: list[str], tables: np.ndarray, which: int = 1, n: int = 10_000) -> dict:
    """One score with a 95 % interval over people."""
    per = summed(people, tables)
    times = draws(people, n)[1]
    return dict(
        value=float(scores(per.sum(0))[which]),
        interval=interval(scores(np.einsum("np,pab->nab", times, per))[:, which]),
    )


def difference(people: list[str], a: np.ndarray, b: np.ndarray, which: int = 1, n: int = 10_000) -> dict:
    """a minus b on the same people: value, 95 % interval, and a two-sided p value from the same samples."""
    A, B, times = summed(people, a), summed(people, b), draws(people, n)[1]
    d = scores(np.einsum("np,pab->nab", times, A))[:, which] - scores(np.einsum("np,pab->nab", times, B))[:, which]
    p = 2 * min((np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1))
    return dict(
        value=float(scores(A.sum(0))[which] - scores(B.sum(0))[which]), interval=interval(d), p=float(min(1, p))
    )


def ratio(people: list[str], up: np.ndarray, down: np.ndarray, n: int = 10_000) -> dict:
    """Sum of ``up`` divided by the sum of ``down`` over all recordings, with a 95 % interval over people."""
    U, D, times = summed(people, np.asarray(up, float)), summed(people, np.asarray(down, float)), draws(people, n)[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(value=float(U.sum() / D.sum()) if D.sum() else np.nan, interval=interval((times @ U) / (times @ D)))


def holm(p: dict[str, float]) -> dict[str, float]:
    """p values corrected for the number of tests (Holm)."""
    out, most = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        most = max(most, min(1.0, (len(p) - i) * p[k]))
        out[k] = most
    return out


def area(score_: np.ndarray, truth: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a true case gets a higher number than a false one."""
    from scipy.stats import rankdata

    truth = np.asarray(truth, bool)
    a, b = truth.sum(), (~truth).sum()
    return float((rankdata(score_)[truth].sum() - a * (a + 1) / 2) / (a * b)) if a and b else np.nan
