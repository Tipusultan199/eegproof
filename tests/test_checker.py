import dataclasses

import numpy as np
import pytest

from eegproof import checker, sheet, tamper
from eegproof.checker import Card, Known

LINES = sheet.lines()


def random_card(seed, lines=12, steps=6, answers=4, reach=2):
    """Any whole numbers will do: the guarantee must not depend on where a card comes from."""
    rng = np.random.default_rng(seed)
    pick = [LINES[i] for i in rng.choice(len(LINES), lines, replace=False)]
    pick[0] = sheet.Value("eyes and front", "follow", "mean")
    edges = np.sort(
        np.where(
            np.array([v.scale for v in pick])[:, None] < 0,
            rng.uniform(-1, 1, (lines, steps - 1)),
            rng.lognormal(3, 0.6, (lines, steps - 1)),
        ),
        1,
    )
    near = rng.integers(-15, 40, (2 * reach + 1, answers, answers))
    near[reach] = 100 * np.eye(answers, dtype=int)
    return (
        Card(
            tuple("ABCDE"[:answers]),
            pick,
            edges,
            rng.integers(-20, 21, (lines, steps, answers)),
            rng.integers(-20, 21, answers),
            near,
        ),
        rng,
    )


def random_readings(card, rng, epochs=60):
    scale = np.array([v.scale for v in card.lines])
    return np.where(scale < 0, rng.uniform(-1, 1, (epochs, len(scale))), rng.lognormal(3, 0.6, (epochs, len(scale))))


def gap(totals):
    """Distance between the best and the second best answer."""
    s = np.sort(totals, 1)
    return s[:, -1] - s[:, -2]


@pytest.mark.parametrize("seed", range(30))
def test_no_allowed_error_changes_a_guaranteed_answer(seed):
    card, rng = random_card(seed)
    v = random_readings(card, rng)
    safe = card.lead(v) > 0
    changed = tamper.worst(v, card, rng)
    assert not (changed & safe).any()
    for _ in range(200):  # and errors that do not come from the attacker's own way of thinking
        gain, e = rng.uniform(0.8, 1.2), rng.uniform(-0.01, 0.01, v.shape)
        assert (card.totals(tamper.shift(v, card, gain, e)).argmax(1) == card.totals(v).argmax(1))[safe].all()


def test_the_attacker_is_strong_and_the_guarantee_is_not_empty():
    safe = changed = total = 0
    for seed in range(30):
        card, rng = random_card(seed, lines=8)
        v = random_readings(card, rng)
        s, c = card.lead(v, amplifier=0.05) > 0, tamper.worst(v, card, rng, amplifier=0.05)
        safe, changed, total = safe + s.sum(), changed + (c & ~s).sum(), total + len(v)
    assert safe > 0.05 * total
    assert changed > 0.8 * (total - safe)  # nearly every answer without a guarantee can really be changed


@pytest.mark.parametrize("seed", range(10))
def test_without_errors_the_lead_is_the_real_one(seed):
    card, rng = random_card(seed)
    v = random_readings(card, rng)
    np.testing.assert_array_equal(card.lead(v, 0, 0), gap(card.totals(v)))


@pytest.mark.parametrize("seed", range(10))
def test_larger_errors_never_give_a_larger_lead(seed):
    card, rng = random_card(seed)
    v = random_readings(card, rng)
    leads = [card.lead(v, r, a) for r, a in ((0, 0), (0.005, 0.02), (0.01, 0.1), (0.01, 0.2), (0.03, 0.3))]
    assert all((b <= a).all() for a, b in zip(leads, leads[1:]))


def test_the_lead_is_never_better_than_the_worst_case_found_by_trying_everything():
    for seed in range(5):
        card, rng = random_card(seed, lines=3, answers=3, reach=0)
        v, scale = random_readings(card, rng, 40), np.array([line.scale for line in card.lines])
        answer, lead, worst = card.totals(v).argmax(1), card.lead(v), np.full(40, 10**9)
        for g in np.linspace(0.8, 1.2, 41):
            grid = np.stack([tamper.shift(v, card, g, np.full(v.shape, e)) for e in np.linspace(-0.01, 0.01, 5)])
            for i in np.ndindex(5, 5, 5):  # every line has its own error
                t = card.totals(np.stack([grid[i[k], :, k] for k in range(3)], 1))
                others = np.where(np.arange(3) == answer[:, None], -(10**9), t).max(1)
                worst = np.minimum(worst, t[np.arange(40), answer] - others)
        assert (lead <= worst).all()
        assert (lead == worst).mean() > 0.7  # and it is close: with few lines it is mostly exact
        assert scale.min() < 0


def test_edges_belong_to_the_step_above():
    card, _ = random_card(0)
    v = np.repeat(card.edges[:, 2][None], 3, 0)
    assert (card.steps(v) == 3).all()
    assert (card.steps(np.nextafter(v, -np.inf)) == 2).all()


# ---- the four questions ----
@pytest.fixture(scope="module")
def case():
    card, rng = random_card(3)
    v = random_readings(card, rng, 80)
    return card, v, dict(card=card.name(), readings=v, answers=card.totals(v).argmax(1))


def ask(case, **changes):
    card, v, claim = case
    return np.array(checker.verdicts(claim | changes, v, np.zeros(0), card))


def test_honest_claims_are_never_rejected(case):
    card, v, _ = case
    got = ask(case)
    assert set(got) <= {checker.PROVEN, checker.OPEN}
    np.testing.assert_array_equal(got == checker.PROVEN, card.lead(v) > 0)
    assert set(ask(case, readings=v * 1.004)) <= {checker.PROVEN, checker.OPEN}  # rounding in a file does not matter


@pytest.mark.parametrize("wrong", [1.02, 0.98, np.nan, np.inf])
def test_a_wrong_reading_is_found_where_it_counts(case, wrong):
    card, v, _ = case
    j = next(i for i, line in enumerate(card.lines) if line.scale == 1)
    forged = v.copy()
    forged[40, j] *= wrong
    rejected = np.flatnonzero(ask(case, readings=forged) == checker.FALSE_READING)
    assert rejected.tolist() == list(range(40 - card.reach, 40 + card.reach + 1))


def test_a_wrong_answer_is_found(case):
    card, _, claim = case
    a = claim["answers"].copy()
    a[7] = (a[7] + 1) % 4
    got = ask(case, answers=a)
    assert got[7] == checker.FALSE_ANSWER and not tamper.rejected(np.delete(got, 7)).any()


def test_another_card_and_wrong_sizes_are_rejected(case):
    _, v, claim = case
    for bad in (
        dict(card="0" * 12),
        dict(readings=v[:-1]),
        dict(readings=v[:, :-1]),
        dict(answers=claim["answers"][:-1]),
    ):
        assert set(ask(case, **bad)) == {checker.FALSE_CARD}


def test_unusual_recordings_are_not_proven(case):
    card, v, claim = case
    k = Known(v.min(0) - 1, v.max(0) + 1, 1, [("front", "height")], np.array([10.0]), np.array([50.0]), 0)
    c = dataclasses.replace(card, known=k)
    claim = claim | dict(card=c.name())
    assert checker.UNUSUAL not in checker.verdicts(claim, v, np.array([20.0]), c)
    assert set(checker.verdicts(claim, v, np.array([60.0]), c)) == {checker.UNUSUAL}  # the night as a whole
    odd = v.copy()
    odd[5, :2] = 1e4  # one reading outside is allowed here, two are not
    odd[9, :1] = 1e4
    got = checker.verdicts(claim | dict(readings=odd, answers=c.totals(odd).argmax(1)), odd, np.array([20.0]), c)
    assert got[5] == checker.UNUSUAL and got[9] != checker.UNUSUAL


# ---- the file ----
def test_a_card_survives_the_file(tmp_path, case):
    card, v, _ = case
    k = Known(
        v.min(0), v.max(0), 2, [("front", "height"), ("back", "peak")], np.array([1.0, 2.0]), np.array([3.0, 4.0]), 1
    )
    for c in (card, dataclasses.replace(card, known=k)):
        c.save(tmp_path / "card.json")
        again = Card.load(tmp_path / "card.json")
        assert again.name() == c.name()
        np.testing.assert_array_equal(again.totals(v), c.totals(v))
        np.testing.assert_array_equal(again.lead(v), c.lead(v))
    assert again.known.night == k.night and again.name() != card.name()


def test_reasons_add_up(case):
    card, v, _ = case
    for e in (0, 30, 79):
        why, totals = checker.reasons(v, e, card, most=99), np.sort(card.totals(v)[e])
        assert why["lead"] == pytest.approx((totals[-1] - totals[-2]) / 100)
        a, b = card.answers.index(why["answer"]), card.answers.index(why["instead_of"])
        assert why["this_epoch"] == card.base[a] - card.base[b] + sum(w["points"] for w in why["lines"])
        assert why["this_epoch"] + why["neighbours"] == pytest.approx(why["lead"])


def test_from_a_recording_to_a_verdict(night):
    _, x, channels = night
    rng = np.random.default_rng(0)
    lines = [v for v in LINES if v.place != "chin" or v.scale != 1][::40]
    v = sheet.values(sheet.measure(x, channels), lines)
    card = Card(
        tuple("ABC"),
        lines,
        np.quantile(v, [0.25, 0.5, 0.75], axis=0).T,
        rng.integers(-20, 21, (len(lines), 4, 3)),
        np.zeros(3, int),
        100 * np.eye(3, dtype=int)[None],
    )
    claim = checker.proof(x, channels, card)
    assert not any(t.startswith("rejected") for t in checker.check(claim, x, channels, card))
    found = tamper.caught(claim, checker.proof(1.7 * x[:, ::-1], channels, card), x, channels, card, rng)
    assert set(found) == set(tamper.FORGERIES)
    assert all(caught >= 0.8 * forged for caught, forged in found.values())
    assert found["another answer"][0] == found["another answer"][1]
    # nobody else in this test
    assert tamper.caught(claim, None, x, channels, card, rng)["the sheet of another person"] == (0, 0)
