import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

from eegproof import stats as S
from eegproof.evaluate import Evaluation, _share
from eegproof.prepare import one_opinion


@pytest.fixture
def answers():
    rng = np.random.default_rng(0)
    y = rng.integers(-1, 5, 800)
    return y, np.where(rng.random(800) < 0.6, np.maximum(y, 0), rng.integers(0, 5, 800))


def test_scores_agree_with_scikit_learn(answers):
    y, p = answers
    got, use = S.scores(S.table(y, p)), y >= 0
    want = (
        (y == p)[use].mean(),
        cohen_kappa_score(y[use], p[use]),
        f1_score(y[use], p[use], average="macro"),
        balanced_accuracy_score(y[use], p[use]),
    )
    np.testing.assert_allclose(got, want)


def test_area_agrees_with_scikit_learn():
    rng = np.random.default_rng(0)
    truth, value = rng.random(300) < 0.3, np.round(rng.normal(size=300), 1)
    assert S.area(value, truth) == pytest.approx(roc_auc_score(truth, value))
    assert np.isnan(S.area(value, np.zeros(300)))


def test_people_and_not_nights_are_the_unit():
    rng = np.random.default_rng(0)
    c = rng.multinomial(400, np.full(25, 1 / 25), 40).reshape(40, 5, 5).astype(float) + 200 * np.eye(5) * rng.random(
        (40, 1, 1)
    )
    width = lambda who: np.ptp(S.score(who, c, n=2000)["interval"])
    many, few = [str(i) for i in range(40)], [str(i // 8) for i in range(40)]
    assert S.score(many, c)["value"] == pytest.approx(S.score(few, c)["value"])
    assert width(few) != width(many)
    same = np.repeat(c[:10], 4, 0)  # four equal nights of ten people tell no more than one night of each
    assert np.ptp(S.score([str(i // 4) for i in range(40)], same, n=2000)["interval"]) == pytest.approx(
        np.ptp(S.score([str(i) for i in range(10)], c[:10], n=2000)["interval"])
    )


def test_differences():
    rng = np.random.default_rng(0)
    who = [str(i) for i in range(60)]
    base = rng.multinomial(300, np.full(25, 1 / 25), 60).reshape(60, 5, 5).astype(float)
    good, better = base + 100 * np.eye(5), base + 130 * np.eye(5)
    d = S.difference(who, better, good)
    assert d["value"] > 0 and d["interval"][0] > 0 and d["p"] < 0.001
    same = S.difference(who, good, good)
    assert same["value"] == 0 and same["p"] == 1


def test_holm():
    p = S.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert p == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})
    assert S.holm({}) == {}


def test_shares_and_their_difference():
    who = ["a", "a", "b", "c"]
    yes = [np.array([True, True, False]), np.array([True]), np.array([False, True]), np.array([True, True])]
    everything = [np.ones(len(v), bool) for v in yes]
    assert _share(who, yes, everything)["value"] == pytest.approx(6 / 8)
    none = [np.zeros(len(v), bool) for v in yes]
    assert np.isnan(_share(who, none, none)["value"])
    d = Evaluation._gap(who, yes, everything, none, everything)
    assert d["value"] == pytest.approx(6 / 8) and 0 < d["interval"][0] <= d["interval"][1] <= 1


def test_one_opinion_from_several_experts():
    y = np.array([[0, 1, 2, 3, -1, 4], [0, 1, 2, 2, -1, 1], [0, 1, 1, 3, -1, 4], [0, 1, 2, 2, -1, 1]], np.int8)
    got = one_opinion(y)
    assert got[:3].tolist() == [0, 1, 2] and got[4] == -1
    # in epochs 3 and 5 it is two against two; experts 1 and 3 always agree with each other and most with the others
    assert got[3] == 2 and got[5] == 1
    np.testing.assert_array_equal(one_opinion(y[0]), y[0])
