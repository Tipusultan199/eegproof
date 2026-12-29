import numpy as np
import pytest

from eegproof import ruler

T = np.arange(ruler.WINDOW) / ruler.RATE
NAMES, MUSCLE = list(ruler.BRAIN), list(ruler.MUSCLE)


def wave(f, height):
    """A steady wave; its height is the distance from the lowest to the highest point.

    It is symmetric, so there is no straight line in it.
    """
    return (height / 2 * np.cos(2 * np.pi * f * (T - T.mean()))).astype(np.float32)


def read(w):
    return dict(zip(NAMES, ruler.brain(w[None])[0].tolist()))


def test_a_spindle_wave_is_measured_in_microvolts():
    r = read(wave(13, 40))
    assert r["height"] == pytest.approx(40, rel=0.005)
    assert r["spindle"] == pytest.approx(40, rel=0.005)
    assert r["spindle part"] == pytest.approx(100, rel=0.005)
    assert r["peak"] == 13
    assert r["sigma share"] > 99
    assert r["sigma"] == pytest.approx(40 / 8**0.5, rel=0.005)  # strength: the root of the mean square
    assert r["slow"] < 0.1 and r["rhythm"] < 0.1


def test_a_slow_wave_is_measured_in_microvolts():
    r = read(wave(1, 120))
    assert r["slow"] == pytest.approx(120, rel=0.005)
    assert r["slow part"] == pytest.approx(100, rel=0.005)
    assert r["delta share"] > 99
    assert r["spindle"] < 0.1


def test_the_strongest_half_second_counts_for_bursts():
    w = wave(13, 30)
    w[: ruler.WINDOW // 2] = 0
    r = read(w)
    assert r["spindle"] == pytest.approx(30, rel=0.1)
    assert r["quiet"] < 0.35 * r["height"]


def test_line_length_and_jump():
    r = read(wave(5, 20))
    assert r["line"] == pytest.approx(2 * 5 * 20, rel=0.03)  # up and down five times in a second
    assert r["jump"] == pytest.approx(20 * np.sin(np.pi * 5 * 0.05), rel=0.03)


def test_offset_and_slope_do_not_matter():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 20, (30, ruler.WINDOW)).astype(np.float32)
    for tool in (ruler.brain, ruler.muscle):
        np.testing.assert_allclose(
            tool(w), tool(w + 300 - 0.7 * np.arange(ruler.WINDOW, dtype=np.float32)), rtol=0.01, atol=0.02
        )


def test_only_microvolts_change_with_the_amplifier():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 20, (50, ruler.WINDOW)).astype(np.float32)
    for tool, names in ((ruler.brain, NAMES), (ruler.muscle, MUSCLE)):
        factor = np.array([3.0 if n in ruler.SCALES else 1.0 for n in names])
        np.testing.assert_allclose(tool(3 * w), tool(w) * factor, rtol=2e-3, atol=1e-3)


def test_nothing_recorded_gives_numbers_and_not_errors():
    w = np.zeros((2, ruler.WINDOW), np.float32)
    assert np.isfinite(ruler.brain(w)).all() and np.isfinite(ruler.muscle(w)).all()
    assert (ruler.brain(w)[:, :12] == 0).all()
    assert (ruler.follow(w, w) == 0).all()


def test_the_chin_only_counts_above_10_hz():
    loud, slow = (dict(zip(MUSCLE, ruler.muscle(wave(f, 20)[None])[0].tolist())) for f in (12, 4))
    assert loud["tone"] == pytest.approx(20, rel=0.05)
    assert dict(zip(MUSCLE, ruler.muscle(wave(20, 20)[None])[0].tolist()))["low"] == pytest.approx(
        20 / 8**0.5, rel=0.005
    )
    assert slow["tone"] < 0.1


def test_eyes_and_front():
    a = np.random.default_rng(0).normal(0, 10, (40, ruler.WINDOW)).astype(np.float32)
    assert ruler.follow(a, a) == pytest.approx(1, abs=1e-4)
    assert ruler.follow(a, -2 * a) == pytest.approx(-1, abs=1e-4)
    assert abs(ruler.follow(a, a[::-1])[:20].mean()) < 0.1


def test_windows():
    w = ruler.windows(np.arange(3000))
    assert w.shape == (29, 200)
    assert w[1, 0] == 100 and w[-1, -1] == 2999


def test_every_measure_has_a_unit_a_name_and_a_meaning():
    assert len(NAMES) == ruler.brain(np.zeros((1, 200))).shape[1] == 21
    assert len(MUSCLE) == ruler.muscle(np.zeros((1, 200))).shape[1] == 5
    assert set(ruler.UNIT.values()) == {"uV", "uV/s", "%", "Hz", "dB", "r"}
    assert all(ruler.LABEL.values()) and all(ruler.MEANING.values())
