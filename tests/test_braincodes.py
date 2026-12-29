"""What can be tested without the weights of BrainCodes. ``eegproof try --braincodes`` uses the real ones."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly, sosfiltfilt

from eegproof import braincodes as B
from eegproof import cli


def test_the_filter_is_the_one_that_its_authors_suggest():
    rng = np.random.default_rng(0)
    # nothing above 25 Hz, so that both ways of resampling agree
    x = resample_poly(rng.normal(0, 20, (2, 3000)), 2, 1, axis=1)
    got = B.BrainCodes.prepare(None, torch.from_numpy(x.astype(np.float32))).numpy()
    want = sosfiltfilt(B.FILTER, resample_poly(x, 5, 2, axis=1), axis=1)
    assert got.shape == want.shape == (2, 15000)
    middle = slice(1500, -1500)
    assert np.abs(got - want)[:, middle].max() < 0.02 * want.std()


def test_drift_is_removed_and_waves_stay():
    t = np.arange(12000) / 100
    x = np.stack([10 * np.sin(2 * np.pi * 10 * t), 100 * np.sin(2 * np.pi * 0.05 * t)]).astype(np.float32)
    y = B.BrainCodes.prepare(None, torch.from_numpy(x)).numpy()[:, 2500:-2500]
    assert y[0].std() == pytest.approx(10 / 2**0.5, rel=0.01)
    assert np.abs(y[1]).max() < 0.1


def test_room_is_made_before_every_night(monkeypatch):
    """PyTorch keeps a plan in GPU memory for every length of a Fourier transform.

    The first full run stopped because of that.
    """
    done = []
    monkeypatch.setattr(torch.backends.cuda, "cufft_plan_cache", SimpleNamespace(clear=lambda: done.append("plans")))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: done.append("reserve"))
    B.make_room(torch.zeros(1))
    assert done == []
    B.make_room(SimpleNamespace(is_cuda=True))
    assert done == ["plans", "reserve"]
    monkeypatch.setattr(B, "make_room", lambda x: done.append(tuple(x.shape)))
    B.BrainCodes.prepare(None, torch.zeros(2, 3000))
    assert done[2:] == [(2, 3000)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_nights_of_many_lengths_do_not_fill_the_gpu():
    assert cli._left_behind() < 1


def test_electrodes_are_averaged_by_area():
    h = torch.arange(6.0).view(1, 6, 1).expand(4, 6, 128)
    full = B.by_area(h, ("F3", "F4", "C3", "C4", "O1", "O2"))
    assert full.shape == (4, 3, 128) and full[0, :, 0].tolist() == [0.5, 2.5, 4.5]
    front = B.by_area(h[:, :2], ("AF7", "AF8"))
    assert front[0, 0, 0] == 0.5 and front[:, 1:].isnan().all()


class Clock(torch.nn.Module):
    """The part of BrainCodes that keeps the table of positions, with the same names."""

    def __init__(self):
        super().__init__()
        self._cached_T, self.table = 0, None

    def forward(self, n, device, dtype):
        if self._cached_T < n:
            self._cached_T, self.table = n, torch.einsum(
                "i,j->ij", torch.arange(n, dtype=torch.float32), torch.tensor([1.0, 0.1])
            )
        return self.table[:n].to(dtype)


def test_the_table_of_positions_is_exact(monkeypatch):
    """On a GPU, einsum is one of the operations that half precision rounds.

    On a processor it is not, so this is imitated here.
    """
    real, device = torch.einsum, torch.device("cpu")
    monkeypatch.setattr(
        torch,
        "einsum",
        lambda how, *x: (
            real(how, *(v.to(torch.bfloat16) for v in x)) if torch.is_autocast_enabled("cpu") else real(how, *x)
        ),
    )
    with torch.autocast("cpu", torch.bfloat16):
        rounded = Clock()
        assert rounded(625, device, torch.float32)[301, 0] == 300  # what would happen
        body = torch.nn.Sequential(Clock(), torch.nn.Identity())
        B.exact_positions(body, 625, device)
        assert torch.equal(body[0](625, device, torch.float32)[:, 0], torch.arange(625.0))
        assert body[0].table.dtype == torch.float32


def test_only_the_tested_version_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "fetch", lambda url: b"something else")
    with pytest.raises(SystemExit, match="is not the tested version of microsoft/BrainCodes"):
        B.get(tmp_path)
    assert not list(tmp_path.rglob("*.py"))


def test_not_too_many_rows_at_once():
    assert B.MOST * 625 < 65_536
