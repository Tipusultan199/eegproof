import numpy as np
import pytest

from eegproof import card, sheet

LINES = [sheet.Value("front", m, "mean") for m in ("slow", "spindle", "beta share", "peak")] + [
    sheet.Value("front", m, "max") for m in ("slow", "spindle", "beta share", "peak")
]
ANSWERS = ("W", "N2", "N3")


def nights(n, rng):
    """Only the first two lines carry information: slow waves for N3, spindles for N2."""
    tables, labels = [], []
    for _ in range(n):
        y = np.repeat(rng.integers(0, 3, 12), 10)
        v = rng.lognormal(3, 0.5, (len(y), len(LINES)))
        v[:, 0] = rng.lognormal(np.where(y == 2, 4.5, 2.5), 0.3)
        v[:, 1] = rng.lognormal(np.where(y == 1, 3.5, 1.5), 0.3)
        y[::17] = -1  # some epochs have no label
        tables.append(v.astype(np.float32))
        labels.append(y)
    return tables, labels


@pytest.fixture(scope="module")
def data():
    return nights(24, np.random.default_rng(0))


def right(c, tables, labels, at):
    y, p = np.concatenate(labels), np.concatenate([c.totals(t[:, at]).argmax(1) for t in tables])
    return (p == y)[y >= 0].mean()


def test_a_card_is_learned_from_labels(data):
    tables, labels = data
    c = card.fit(tables[:16], labels[:16], LINES, ANSWERS, keep=3, steps_=120)
    assert len(c.lines) == 3 and set(LINES[:2]) <= set(c.lines)
    assert right(c, tables[16:], labels[16:], [LINES.index(v) for v in c.lines]) > 0.93
    for part in (c.points, c.base, c.near):
        assert part.dtype == np.int64
    assert np.abs(c.points).max() == card.TOP
    assert c.reach == card.REACH and c.edges.shape == (3, card.STEPS - 1)
    np.testing.assert_array_equal(c.near[c.reach], 100 * np.eye(3))
    assert (np.diff(c.edges, axis=1) >= 0).all()


def test_a_card_is_learned_from_a_teachers_opinion(data):
    tables, labels = data
    soft = [
        np.where(y[:, None] < 0, 1 / 3, 0.9 * (np.arange(3) == y[:, None]) + 0.05).astype(np.float32) for y in labels
    ]
    c = card.fit(tables[:16], soft[:16], LINES, ANSWERS, keep=8, steps_=120)
    assert right(c, tables[16:], labels[16:], list(range(8))) > 0.93


def test_what_a_card_knows(data):
    tables = [np.concatenate([t] * 10) for t in data[0]]
    u = np.stack([sheet_values()] * 24) * np.random.default_rng(0).uniform(0.8, 1.2, (24, len(sheet_values())))
    k = card.know(tables[:16], u[:16], LINES, tables[16:], u[16:])
    assert np.mean([k.epochs(t).mean() for t in tables[16:]]) >= card.PASS
    assert np.mean([k.whole(v) for v in u[16:]]) >= card.PASS
    far = tables[0] * 20
    assert not k.epochs(far).any() and not k.whole(u[0] * 20)
    wider = card.meet(k, [far], u[:2] * 20)
    assert (wider.low <= k.low).all() and (wider.high >= k.high).all()
    assert wider.epochs(far).mean() > 0.9 and wider.epochs(tables[0]).mean() >= k.epochs(tables[0]).mean()


def sheet_values():
    return 10 + np.arange(len(card.night_values(LINES)), dtype=float)


def test_cards_without_microvolts_do_not_look_at_them():
    ratios = [
        sheet.Value("front", "beta share", "mean"),
        sheet.Value("front", "slow", "mean", True),
        sheet.Value("chin", "tone", "mean", True),
    ]
    assert {m for _, m in card.night_values(ratios)} & {"height", "slow"} == set()
    assert ("front", "height") in card.night_values(LINES)
    assert {p for p, _ in card.night_values(ratios)} == {"front"}
