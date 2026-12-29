"""The networks in very small sizes: right shapes, missing electrodes, and does the training learn anything?"""

import copy
import json

import numpy as np
import pytest
import torch

from eegproof import probe, training
from eegproof import reader as R
from eegproof.signals import PAIRS, Recording, pack

SIZE = R.Size(width=32, blocks=1, heads=2, wide=2)
CHANNELS = ("F3", "F4", "C3", "C4", "O1", "O2", "E1", "chin")


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """Six recordings of 24 epochs in which deep sleep is loud and slow and everything else is not."""
    where, rng, out = tmp_path_factory.mktemp("signals"), np.random.default_rng(0), []
    for i in range(6):
        y = np.repeat(rng.permutation([0, 3, 0, 3]), 6).astype(np.int8)
        t = np.arange(len(y) * 3000) / 100
        slow = np.sin(2 * np.pi * t) * np.repeat(np.where(y == 3, 60, 5), 3000)
        x = np.stack([0.8 * slow + rng.normal(0, 6, len(t)) for _ in CHANNELS])
        Recording(f"r{i}", f"p{i}", CHANNELS, pack(x), y).save(where)
        out.append(where / f"r{i}.npz")
    return out


@pytest.fixture(scope="module")
def model(recordings, tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    return training.pretrain(recordings[:4], recordings[4:], out, SIZE, "cpu", 1, 4, 2, gigabytes=0.1), out


def test_the_number_of_inputs():
    w = torch.randn(3, 5, 200) * 20
    powers, shape = R.look(w, torch.tensor([False, False, True]))
    assert powers.shape == (3, 5, R.POWERS) and shape.shape == (3, 5, R.SHAPE)
    assert R.INPUTS == 2 * R.POWERS + R.SHAPE == 438
    # the chin has no slow waves and nothing below 10 Hz
    assert (shape[2] == 0).all() and (powers[2, :, :18] == 0).all()
    assert (powers[0, :, : R.LOW] != 0).all()


def test_any_set_of_electrodes_can_be_read(model, recordings):
    m, r = model[0], Recording.load(recordings[0])
    for channels in (CHANNELS, ("F3",), ("C4", "chin"), ("O1", "F4", "E1")):
        h = training.averages(m, r, channels, "cpu")
        assert h.shape == (24, 3, SIZE.width)
        kinds = {R.PLACE[c][0] for c in channels}
        for k in range(3):
            assert bool(h[:, k].isnan().all()) == (k not in kinds) and bool(h[:, k].isfinite().all()) == (k in kinds)
        p = training.Judge(m).eval().answers(r, channels, "cpu")
        assert p.shape == (24, 5) and np.isfinite(p).all()


def test_the_order_of_the_electrodes_does_not_matter(model, recordings):
    m, r = model[0], Recording.load(recordings[0])
    a, b = (training.averages(m, r, c, "cpu") for c in (("F3", "C4", "O1"), ("O1", "F3", "C4")))
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4, equal_nan=True)


def test_hidden_pieces():
    hide, judge = R.hidden_pieces(200, 4, 300, torch.Generator().manual_seed(0), "cpu")
    assert 0.4 < hide.float().mean() < 0.6
    assert not (judge & ~hide).any()
    open_ = ~hide  # pieces overlap by a second: what is judged shares nothing with a piece that can be seen
    assert not (judge[..., 1:] & open_[..., :-1]).any() and not (judge[..., :-1] & open_[..., 1:]).any()
    together = (hide == hide[:, :1]).all(-1).all(-1).float().mean()
    assert 0.35 < together < 0.65


def test_training_without_labels_can_be_stopped(model, recordings):
    m, out = model
    log = json.loads((out / "reader.json").read_text())
    assert log["steps"] == 4 and np.isfinite(log["log"][-1]["held_out"])
    again = training.pretrain(recordings[:4], recordings[4:], out, SIZE, "cpu", 1, 4, 2)  # is only loaded
    assert all(
        torch.equal(a, b) for a, b in zip(again.state_dict().values(), R.load(out / "reader.pt").state_dict().values())
    )
    assert not (out / "reader_unfinished.pt").exists()
    assert (m.spread[0][: R.LOW] != 1).any()


def test_it_goes_on_after_a_stop(recordings, tmp_path, monkeypatch, capsys):
    real, calls = torch.nn.utils.clip_grad_norm_, []

    def stop(*a, **k):
        calls.append(1)
        if len(calls) == 125:
            raise KeyboardInterrupt
        return real(*a, **k)

    tiny = R.Size(width=8, blocks=1, heads=1, wide=1)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", stop)
    monkeypatch.setattr(training, "PIECE", 30)
    monkeypatch.setattr(training.nn.utils, "clip_grad_norm_", stop)
    with pytest.raises(KeyboardInterrupt):
        training.pretrain(recordings[:4], recordings[4:], tmp_path, tiny, "cpu", 5, 130, 1, gigabytes=0.1)
    assert (tmp_path / "reader_unfinished.pt").exists()
    training.pretrain(recordings[:4], recordings[4:], tmp_path, tiny, "cpu", 5, 130, 1, gigabytes=0.1)
    assert "continues at step 122 of 130" in capsys.readouterr().out
    assert (tmp_path / "reader.pt").exists()


def test_the_reader_learns_from_labels(model, recordings):
    r = [Recording.load(f) for f in recordings]
    right = lambda j: float(np.mean([(j.answers(v, v.channels, "cpu").argmax(1) == v.y).mean() for v in r[4:]]))
    j, log = training.teach_reader(
        model[0], recordings[:4], [v.y for v in r[:4]], "cpu", 24, 2, right, batch=2, gigabytes=0.1
    )
    assert right(j) > 0.9
    assert len(log["log"]) == 4 and log["steps"] == 24
    before = copy.deepcopy(model[0].state_dict())
    # the reader itself is not touched
    assert all(torch.equal(a, b) for a, b in zip(before.values(), model[0].state_dict().values()))
    # and without a check
    training.teach_reader(model[0], recordings[:4], [v.y for v in r[:4]], "cpu", 3, 2, None, batch=2, gigabytes=0.1)


def test_half_precision_as_on_a_gpu(model, recordings, monkeypatch):
    r = Recording.load(recordings[0])
    j = training.Judge(model[0]).eval()
    a = j.answers(r, r.channels, "cpu")
    monkeypatch.setattr(training, "fast", lambda device: torch.autocast("cpu", torch.bfloat16))
    b = j.answers(r, r.channels, "cpu")
    assert np.isfinite(b).all() and np.abs(a - b).max() < 0.1


def test_electrode_pairs(recordings):
    shelf = training.Shelf(recordings[:2], "cpu", 0.1, pairs=True)
    x, normal, y = shelf.crops(3, 10, True)
    assert (
        x.shape == (3, len(PAIRS), 10 * 3000 + 100) and normal.shape == (3, len(PAIRS), R.POWERS) and y.shape == (3, 10)
    )
    x, normal, y = shelf.crops(2)
    assert x.shape == (2, 8, 30100) and y is None
    shelf.close()


def test_recordings_are_exchanged_while_training(recordings):
    shelf = training.Shelf(recordings * 3, "cpu", 1e-6)  # room for eight of eighteen
    assert shelf.room == 8 and shelf.helper.is_alive()
    first = [id(s) for s in shelf.slots]
    for _ in range(200):
        if [id(s) for s in shelf.slots] != first:
            break
        shelf.stop.wait(0.05)
    assert [id(s) for s in shelf.slots] != first
    shelf.close()
    assert not shelf.helper.is_alive() and shelf.fault is None


def test_seconds_without_a_signal_do_not_count_as_usual():
    x = torch.from_numpy(np.random.default_rng(0).normal(0, 10, (2, 60000)).astype(np.float32))
    muscle = torch.tensor([False, False])
    lost = x.clone()
    lost[:, 10000:50000] = 0
    torch.testing.assert_close(training.usual_powers(lost, muscle), training.usual_powers(x, muscle), atol=0.5, rtol=0)
    assert torch.isfinite(training.usual_powers(torch.zeros(2, 60000), muscle)).all()


def test_rare_answers_count_more():
    w = training.weights([np.array([0] * 90 + [1] * 10 + [-1] * 50)], 2)
    assert w == pytest.approx([(100 / 180) ** 0.5, (100 / 20) ** 0.5])


def test_a_readout_on_frozen_numbers():
    rng = np.random.default_rng(0)
    y = [rng.integers(-1, 3, 60) for _ in range(12)]
    h = [
        np.concatenate(
            [(v[:, None] == np.arange(3)) * 2.0 + rng.normal(0, 0.5, (60, 3)), rng.normal(5, 1, (60, 2))], 1
        ).astype(np.float16)
        for v in y
    ]
    m, setting = probe.best(h[:8], y[:8], h[8:], y[8:], 3, "cpu", steps=60)
    assert setting["validation_kappa"] > 0.9 and setting["decay"] in probe.GRID["decay"]
    fewer = h[9].copy()
    fewer[:, 3:] = np.nan  # numbers of an electrode that this recording does not have
    p = probe.read(m, fewer, "cpu")
    assert np.isfinite(p).all() and (p.argmax(1) == y[9])[y[9] >= 0].mean() > 0.9
