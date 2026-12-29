import numpy as np

from eegproof import ruler, sheet


def test_one_table_for_each_place(night):
    y, x, channels = night
    s = sheet.measure(x, channels)
    assert set(s) == {*sheet.PLACES, "eyes and front"}
    for place, t in s.items():
        assert t.shape == (len(y), len(sheet.MEASURES[place]), 3)
        average, largest, smallest = np.moveaxis(t, -1, 0)
        assert (smallest <= average + 1e-4).all() and (average <= largest + 1e-4).all()


def test_an_incomplete_epoch_at_the_end_is_left_out(night):
    _, x, channels = night
    assert len(sheet.measure(x[:, :-1], channels)["front"]) == 39


def test_a_lost_electrode_is_the_same_as_none(night):
    _, x, channels = night
    lost = x.copy()
    lost[channels.index("F3")] = 0
    alone = [i for i, c in enumerate(channels) if c != "F3"]
    a, b = sheet.measure(lost, channels), sheet.measure(x[alone], tuple(channels[i] for i in alone))
    np.testing.assert_allclose(a["front"], b["front"], rtol=1e-5)
    np.testing.assert_allclose(a["middle"], b["middle"], rtol=1e-5)


def test_seconds_without_a_signal_do_not_count(night):
    _, x, channels = night
    part = x.copy()
    part[:, 5 * 3000 : 5 * 3000 + 1000] = 0  # the first ten seconds of epoch 5
    s = sheet.measure(part, channels)
    assert not sheet.silent(s)[5]
    smallest = s["front"][5, 0, list(sheet.STATS).index("min")]
    assert smallest > sheet.SILENT


def test_epochs_without_a_signal(night):
    _, x, channels = night
    part = x.copy()
    part[:, 8 * 3000 : 10 * 3000] = 0
    s = sheet.measure(part, channels)
    assert np.flatnonzero(sheet.silent(s)).tolist() == [8, 9]
    assert (s["back"][8:10] == 0).all()
    kept = np.delete(s["front"], [8, 9], 0)
    np.testing.assert_allclose(sheet.usual(s["front"], "front"), sheet.usual(kept, "front"))
    v = sheet.values(s, sheet.lines())
    assert np.isfinite(v).all()


def test_usual_is_the_middle_of_the_night_and_the_calmest_tenth_of_the_chin(night):
    _, x, channels = night
    s = sheet.measure(x, channels)
    lines = [sheet.Value("front", "slow", "mean", True), sheet.Value("chin", "tone", "mean", True)]
    v = sheet.values(s, lines)
    assert np.median(v[:, 0]) == np.float32(1) or abs(np.median(v[:, 0]) - 1) < 0.05
    assert abs((v[:, 1] < 1).mean() - 0.1) < 0.03


def test_the_amplifier_changes_microvolts_and_nothing_else(night):
    _, x, channels = night
    lines = sheet.lines()
    scale = np.array([v.scale for v in lines])
    a, b = (sheet.values(sheet.measure(g * x, channels), lines) for g in (1.0, 1.2))
    np.testing.assert_allclose(b, np.where(scale == 1, 1.2 * a, a), rtol=2e-3, atol=2e-3)
    assert (a[:, scale == 1] >= 0).all()  # the proof of the guarantee needs this


def test_lines():
    everything = sheet.lines()
    assert len(set(everything)) == len(everything)
    assert all(v.scale != 1 for v in sheet.lines(absolute=False))
    assert not any(v.usual and v.measure not in ruler.SCALES for v in everything)
    assert "eyes and front" not in {v.place for v in sheet.lines(("front", "middle"))}
    assert str(sheet.Value("back", "spindle", "max")) == "largest spindle height, back"
    assert (
        sheet.Value("back", "spindle", "max").unit == "µV"
        and sheet.Value("back", "spindle", "max", True).unit == "× usual"
    )


def test_what_is_usual_in_a_night(night):
    _, x, channels = night
    s = sheet.measure(x, channels)
    u = sheet.nightly(s, [("front", "slow"), ("back", "beta share")])
    assert u[0] == np.median(s["front"][:, list(ruler.BRAIN).index("slow"), 0])
    assert u[1] == np.median(s["back"][:, list(ruler.BRAIN).index("beta share"), 0])
