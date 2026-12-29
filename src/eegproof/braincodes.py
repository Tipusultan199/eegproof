"""Microsoft's BrainCodes for comparison: frozen as released, and trained further with sleep stages.

Code and weights come from the official repositories at fixed versions and are checked against the checksums below;
nothing of them is copied into this project. BrainCodes sees brain channels only, at 250 Hz, filtered to 0.5-40 Hz as
its authors suggest. The training follows their paper (arXiv 2610.29320, section 3.3); on top sits the same model along
the night that the EEGProof reader has.
"""

from __future__ import annotations

import hashlib
import sys
import types
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfreqz
from torch import nn
from torch.nn import functional as F

from . import training
from .reader import Night
from .signals import Recording
from .web import fetch

PARTS = {
    "microsoft/BrainCodes": (
        "b075ec094633f0cc5293681030d1e00dc1cb9e18",
        {
            "braincodes/__init__.py": "08bf57c72f9b548c",
            "braincodes/api.py": "32d27a87a8025252",
            "braincodes/backbone.py": "19304321a801fc20",
            "braincodes/channels.py": "f2f62f557d1e1702",
            "braincodes/classifier.py": "92e49371f2da39eb",
            "braincodes/preprocess.py": "5f17fe390ccb5f10",
            "weights/braincodes.pt": "f173669f2924e425",
        },
    ),
    "klean2050/BioCodec-release": (
        "575bf6ea7ae14a34754b217d9b940597a16951bd",
        {
            "biocodec/__init__.py": "e3b0c44298fc1c14",
            "biocodec/model.py": "5ed36675df8c550d",
            "biocodec/modules/__init__.py": "a0d9cd2f90234348",
            "biocodec/modules/conv.py": "e7299ce8edfa2605",
            "biocodec/modules/seanet.py": "3d2cc86aa23be09a",
            "biocodec/quantization/__init__.py": "3a2f24b561dbb7e3",
            "biocodec/quantization/core_vq.py": "8d4848dfa7541a47",
            "biocodec/quantization/quantizer.py": "4b6c772d4a52720c",
            "biocodec/spectra.py": "d1704e1acd600c67",
            "biocodec/utils.py": "a19a2674c9ba32fb",
            "biocodec_ckpt.pt": "b8b5c864bd92242a",
        },
    ),
}
# Electrode positions (mm) from the standard 10-05 table that BrainCodes reads with the MNE package (BSD-3). With this
# small table MNE is not needed.
WHERE = {
    "Fp1": (-29.4367, 83.9171, -6.99),  "Fp2": (29.8723, 84.8959, -7.08),   "F7": (-70.2629, 42.4743, -11.42),
    "F3": (-50.2438, 53.1112, 42.192),  "Fz": (0.3122, 58.512, 66.462),     "F4": (51.8362, 54.3048, 40.814),
    "F8": (73.0431, 44.4217, -12.0),    "C3": (-65.3581, -11.6317, 64.358), "Cz": (0.4009, -9.167, 100.244),
    "C4": (67.1179, -10.9003, 63.58),   "P3": (-53.0073, -78.7878, 55.94),  "Pz": (0.3247, -81.115, 82.615),
    "P4": (55.6667, -78.5602, 56.561),  "O1": (-29.4134, -112.449, 8.839),  "O2": (29.8426, -112.156, 8.8),
    "AF7": (-54.8397, 68.5722, -10.59), "AF8": (55.7433, 69.6568, -10.755), "T3": (-84.1611, -16.0187, -9.346),
    "T4": (85.0799, -15.0203, -9.49),   "T5": (-72.4343, -73.4527, -2.487), "T6": (73.0557, -73.0683, -2.54),
}  # fmt: skip
RATE, FILTER = 250, butter(4, [0.5, 40], "bandpass", fs=250, output="sos")
# epochs at a time: each has 625 pieces of time, and some versions of PyTorch cannot handle more than 65,535 rows of
# attention on a GPU
MOST = 100


def get(folder: Path) -> Path:
    """Fetches the needed files of the two repositories once, and refuses anything that is not exactly the tested
    version.
    """
    for repo, (version, files) in PARTS.items():
        for name, mark in files.items():
            file = folder / repo.split("/")[1] / name
            raw = (
                file.read_bytes()
                if file.exists()
                else fetch(f"https://raw.githubusercontent.com/{repo}/{version}/{name}")
            )
            if hashlib.sha256(raw).hexdigest()[:16] != mark:
                raise SystemExit(f"{name} is not the tested version of {repo}")
            if not file.exists():
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(raw)
    return folder


def make_room(x: torch.Tensor) -> None:
    """Before the Fourier transform of a whole night on a GPU.

    PyTorch keeps a plan for every length that it has seen in GPU memory, up to 4,096 of them, and every night has a
    length of its own: the memory would be full after some hundred nights. Memory that PyTorch only holds in reserve is
    given back too, because plans are not made from it.
    """
    if x.is_cuda:
        torch.backends.cuda.cufft_plan_cache.clear()
        torch.cuda.empty_cache()


class BrainCodes:
    def __init__(self, folder: Path, device: str = "cpu"):
        folder = get(Path(folder)).resolve()
        table = types.ModuleType("mne.channels")
        table.make_standard_montage = lambda name: types.SimpleNamespace(
            get_positions=lambda: {"ch_pos": {k: np.array(v) for k, v in WHERE.items()}}
        )
        if "mne" not in sys.modules:
            sys.modules["mne"], sys.modules["mne.channels"] = types.ModuleType("mne"), table
            sys.modules["mne"].channels = table
        sys.path[:0] = [str(folder / "BrainCodes"), str(folder / "BioCodec-release")]
        try:
            import biocodec.model  # noqa: F401  (BrainCodes looks for it later, when the search path is back to normal)
            from braincodes import BrainCodesModel
        finally:
            del sys.path[:2]
        self.folder, self.device, self.kind = folder, device, BrainCodesModel
        self.models: dict[tuple, object] = {}

    def model(self, channels: tuple[str, ...]):
        if channels not in self.models:
            self.models[channels] = self.kind.from_pretrained(
                list(channels),
                codec_ckpt=str(self.folder / "BioCodec-release" / "biocodec_ckpt.pt"),
                device=self.device,
            )
        return self.models[channels]

    def prepare(self, x: torch.Tensor, rate: int = 100) -> torch.Tensor:
        """(channels, samples) in microvolts -> 250 Hz, 0.5-40 Hz.

        The same filter that BrainCodes suggests, applied forwards and backwards, as one step.
        """
        make_room(x)
        n = x.shape[1]
        out = n * RATE // rate
        extra = 4 * rate  # mirrored ends, so that the filter does not ring at the start and the end
        y = torch.cat(
            [2 * x[:, :1] - x[:, 1 : extra + 1].flip(1), x, 2 * x[:, -1:] - x[:, -extra - 1 : -1].flip(1)], 1
        ).double()
        F = torch.fft.rfft(y, dim=1)
        f = np.fft.rfftfreq(y.shape[1], 1 / rate)
        gain = np.abs(sosfreqz(FILTER, f, fs=RATE)[1]) ** 2
        size = y.shape[1] * RATE // rate
        z = torch.fft.irfft(F * torch.from_numpy(gain).to(F), size, dim=1) * (RATE / rate)
        a = extra * RATE // rate
        return z[:, a : a + out].float()

    @torch.no_grad()
    def epochs(
        self, x: torch.Tensor, channels: tuple[str, ...], seconds: int = 30, at_once: int = MOST
    ) -> torch.Tensor:
        """(epochs, channels, 128): the frozen description of each epoch, averaged over time, one per channel."""
        m, y = self.model(channels), self.prepare(x)
        n = y.shape[1] // (seconds * RATE)
        y = y[:, : n * seconds * RATE].view(len(channels), n, -1).transpose(0, 1)
        return torch.cat([m.embed(part, pool="none").mean(2) for part in y.split(at_once)])

    @torch.no_grad()
    def codes(self, x: torch.Tensor, channels: tuple[str, ...], seconds: int = 30, at_once: int = 128) -> torch.Tensor:
        """(epochs, channels, 625, 6) codes, as bytes."""
        m, y = self.model(channels), self.prepare(x)
        n = y.shape[1] // (seconds * RATE)
        y = y[:, : n * seconds * RATE].view(len(channels), n, -1).transpose(0, 1)
        return torch.cat([m.tokenize(part).to(torch.uint8) for part in y.split(at_once)])


AREA = {"F3": 0, "F4": 0, "AF7": 0, "AF8": 0, "C3": 1, "C4": 1, "O1": 2, "O2": 2}
LONG = 40  # epochs along the night during training


def brain_channels(r: Recording) -> tuple[str, ...]:
    return tuple(c for c in r.channels if c in WHERE)


def exact_positions(body: nn.Module, pieces: int, device: torch.device) -> None:
    """BrainCodes makes its table of positions in time when it first needs it.

    In the half precision of a GPU this table would be wrong for long inputs (whole numbers above 256 are rounded), so
    it is made here beforehand, in full precision, as its authors' own interface does.
    """
    with torch.autocast(device.type, enabled=False):
        for m in body.modules():
            if hasattr(m, "_cached_T"):
                m(pieces, device, torch.float32)


def by_area(h: torch.Tensor, channels: tuple[str, ...]) -> torch.Tensor:
    """(epochs, channels, 128)
    -> (epochs, 3, 128): average over the electrodes at the front, in the middle and at the back; NaN where there is
    none.
    """
    at = torch.tensor([AREA[c] for c in channels], device=h.device)
    return torch.stack(
        [h[:, at == k].mean(1) if bool((at == k).any()) else torch.full_like(h[:, 0], float("nan")) for k in range(3)],
        1,
    )


class Tuned(nn.Module):
    """The transformer of BrainCodes and the model along the night, trained together.

    The tokenizer stays as it is, as in the paper.
    """

    def __init__(self, bc: BrainCodes, channels: tuple[str, ...], answers: int = 5):
        super().__init__()
        self.bc = [bc]  # in a list: not a part of this network
        self.body, self.night = bc.kind.from_pretrained(
            list(channels), codec_ckpt=str(bc.folder / "BioCodec-release" / "biocodec_ckpt.pt"), device=bc.device
        ).backbone, Night(128, answers=answers)
        for p in self.body.tokenizer.parameters():
            p.requires_grad_(False)

    def averages(self, codes: torch.Tensor, channels: tuple[str, ...]) -> torch.Tensor:
        """(epochs, channels, 625, 6) codes -> (epochs, 3, 128)"""
        self.body.set_coords(self.bc[0].model(channels).backbone.coords)
        exact_positions(self.body, codes.shape[2], codes.device)
        h = torch.cat([self.body(part, already_tokenized=True)["bottleneck_per_chan"] for part in codes.split(MOST)])
        self.body.backbone.last_bottleneck = None
        return by_area(h, channels)

    @torch.no_grad()
    def answers(self, codes: np.ndarray, channels: tuple[str, ...]) -> np.ndarray:
        """(epochs, channels, 625, 6) codes of a whole night -> (epochs, answers): logarithms of the chances."""
        device, out = self.bc[0].device, []
        for part in torch.from_numpy(codes).split(MOST):
            with training.fast(device):
                out.append(self.averages(part.to(device), channels).float())
        return training.along(self.night, torch.cat(out), LONG)


def lessons(
    codes: list[np.ndarray],
    labels: list[np.ndarray],
    channels: tuple[str, ...],
    device: str,
    seed: int,
    batch: int,
    long: int = LONG,
) -> Callable:
    """Random stretches of labelled nights: with all electrodes, with one from each area, or with the front alone as in
    a headband.
    """
    rng = np.random.default_rng(seed)
    area = [[i for i, c in enumerate(channels) if AREA[c] == k] for k in range(3)]
    share = np.array([len(c) for c in codes], float)

    def draw(m: Tuned):
        dice = rng.random()
        rows = (
            list(range(len(channels))) if dice < 0.5 else [int(rng.choice(a)) for a in area] if dice < 0.75 else area[0]
        )
        c, y = [], []
        for i in rng.choice(len(codes), batch, p=share / share.sum()):
            s = int(rng.integers(0, max(1, len(codes[i]) - long + 1)))
            part = torch.from_numpy(codes[i][s : s + long][:, rows])
            c.append(F.pad(part, (0, 0, 0, 0, 0, 0, 0, long - len(part))))
            y.append(F.pad(torch.from_numpy(labels[i][s : s + long].astype(np.int64)), (0, long - len(part)), value=-1))
        c = torch.stack(c).to(device, non_blocking=True)
        with training.fast(device):
            e = m.averages(c.flatten(0, 1), tuple(channels[i] for i in rows)).view(batch, long, 3, -1)
            return m.night(e), torch.stack(y).to(device)

    return draw


def tune(
    bc: BrainCodes,
    codes: list[np.ndarray],
    labels: list[np.ndarray],
    channels: tuple[str, ...],
    steps: int,
    minutes: float,
    check: Callable,
    batch: int = 4,
    seed: int = 0,
) -> tuple[Tuned, dict]:
    torch.manual_seed(seed)
    m = Tuned(bc, channels).to(bc.device)
    groups = [(1.0, [p for p in m.parameters() if p.requires_grad])]
    return training.teach(
        m,
        groups,
        lessons(codes, labels, channels, bc.device, seed, batch),
        training.weights(labels),
        bc.device,
        steps,
        minutes,
        5e-4,
        0.01,
        check,
        seed,
    )
