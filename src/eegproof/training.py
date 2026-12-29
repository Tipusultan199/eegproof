"""Training on one GPU: the reader without labels, and both foundation models with the experts' sleep stages."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import reader as R
from .signals import PAIRS, UNIT, Recording

PIECE = 300  # seconds: how much the reader sees at once
LONG = 80  # epochs: how much of the night the model along the night sees at once


def say(text: str) -> None:
    print(f"  {time.strftime('%H:%M:%S')}  {text}", flush=True)


def fast(device) -> torch.autocast:
    return torch.autocast("cuda", torch.bfloat16, enabled=torch.device(device).type == "cuda")


def weights(labels: list[np.ndarray], answers: int = 5) -> np.ndarray:
    """Rare answers count more: the square root of how rare they are."""
    n = np.bincount(np.concatenate([v[v >= 0] for v in labels]), minlength=answers)
    return np.sqrt(n.sum() / (answers * np.maximum(n, 1)))


def usual_powers(x: torch.Tensor, muscle: torch.Tensor) -> torch.Tensor:
    """(channels, samples) in microvolts
    -> (channels, 194): the middle value of each power, from every fifth second with a signal.
    """
    w = R.cut(x)[:, ::5]
    nothing = (w.amax(-1) - w.amin(-1) < 0.5)[..., None]
    p = torch.cat([R.look(v, muscle)[0] for v in w.split(2000, 1)], 1)
    return torch.nan_to_num(p.masked_fill(nothing, float("nan")).nanmedian(1).values, nan=-2.0)


class Shelf:
    """Recordings in GPU memory.

    If they do not fit all at once, a helper thread keeps exchanging them during the training.
    """

    def __init__(self, files: list[Path], device, gigabytes: float, seed: int = 0, pairs: bool = False):
        self.files, self.device, self.pick, self.pairs = list(files), device, np.random.default_rng(seed), pairs
        size = np.mean([f.stat().st_size for f in self.files]) / 1e9
        self.room = min(len(self.files), max(8, int(gigabytes / size)))
        self.channels = Recording.load(self.files[0]).channels
        order = self.pick.permutation(len(self.files))
        self.slots = [self._load(self.files[i]) for i in order[: self.room]]
        self.sizes = np.array([s[0].shape[1] for s in self.slots], float)
        self.stop, self.fault = threading.Event(), None
        self.helper = (
            threading.Thread(target=self._exchange, args=(list(order[self.room :]),), daemon=True)
            if self.room < len(self.files)
            else None
        )
        if self.helper:
            self.helper.start()

    @torch.no_grad()
    def _load(self, file: Path):
        r = Recording.load(file)
        x = torch.from_numpy(r.x).to(self.device)
        normal = usual_powers(x.float() * UNIT, R.places(r.channels, self.device)[0] == 2)
        two = (
            usual_powers(self._pairs(x.float() * UNIT), torch.zeros(len(PAIRS), device=self.device))
            if self.pairs
            else None
        )
        return x, normal, torch.from_numpy(r.y.astype(np.int64)).to(self.device), two

    def _pairs(self, x: torch.Tensor) -> torch.Tensor:
        """(..., channels, samples) against the ear -> (..., 4, samples) between two electrodes on the head."""
        a, b = ([self.channels.index(p[k]) for p in PAIRS.values()] for k in (0, 1))
        return x[..., a, :] - x[..., b, :]

    def _exchange(self, waiting: list[int]) -> None:
        turn = 0
        try:
            while not self.stop.is_set():
                if not waiting:
                    waiting = list(self.pick.permutation(len(self.files)))
                self.slots[turn] = new = self._load(self.files[waiting.pop()])
                self.sizes[turn] = new[0].shape[1]
                turn = (turn + 1) % self.room
        except Exception as e:  # noqa: BLE001  (reported by the training loop)
            self.fault = e

    def crops(self, n: int, epochs: int | None = None, pairs: bool = False):
        """n random pieces, all with the same electrodes: signals (n, channels, samples), usual powers, and labels if
        ``epochs`` is given.

        Without ``epochs`` a piece can start at any sample. With it, a piece starts at the beginning of an epoch.
        """
        if self.fault:
            raise self.fault
        slots, sizes = list(self.slots), self.sizes.copy()
        need = (epochs * 30 if epochs else PIECE) * R.RATE + R.RATE
        share = np.maximum(sizes - need, 1)
        x, normal, y = [], [], []
        for i in self.pick.choice(len(slots), n, p=share / share.sum()):
            v, u, labels, two = slots[i]
            if epochs:
                e = int(self.pick.integers(0, max(1, len(labels) - epochs + 1)))
                y.append(F.pad(labels[e : e + epochs], (0, max(0, epochs - (len(labels) - e))), value=-1))
                a = e * 30 * R.RATE
            else:
                a = int(self.pick.integers(0, max(1, v.shape[1] - need + 1)))
            piece = v[:, a : a + need]
            x.append(F.pad(piece, (0, need - piece.shape[1])))
            normal.append(two if pairs else u)
        x = torch.stack(x).float() * UNIT
        return self._pairs(x) if pairs else x, torch.stack(normal), torch.stack(y) if epochs else None

    def close(self) -> None:
        self.stop.set()
        if self.helper:
            self.helper.join()


def numbers(
    model: R.Reader, x: torch.Tensor, normal: torch.Tensor, kind: torch.Tensor, shake: torch.Generator | None = None
):
    """(n, channels, samples) microvolts -> input numbers.

    ``shake`` changes loudness and tone a little, like another amplifier would.
    """
    powers, shape = R.look(R.cut(x).transpose(0, 1), kind == 2)
    powers, shape = powers.transpose(0, 1), shape.transpose(0, 1)
    if shake is not None:
        n, c = x.shape[:2]
        f = torch.cat([torch.arange(1, R.LOW + 1) / 2, (torch.arange(1, 23) * 2).repeat(7)]).to(x.device)
        gain, tilt = torch.randn(2, n, c, 1, generator=shake).to(x.device) * torch.tensor(
            [0.1, 0.05], device=x.device
        ).view(2, 1, 1, 1)
        # in powers of ten: about 12 % in amplitude
        change = (gain + tilt * torch.log2(f / 8)) * (model.spread[kind] != 1)[None]
        powers, normal = powers + change[:, :, None], normal + change
        shape = torch.asinh(torch.sinh(shape) * 10 ** (gain / 2)[..., None])
    return model.numbers(powers, shape, normal, kind)


def measure_inputs(model: R.Reader, shelf: Shelf, kind: torch.Tensor, rounds: int = 20) -> None:
    """Average and spread of the powers for each kind of signal (the chin muscle relative to its usual level)."""
    rows = [[], [], []]
    for _ in range(rounds):
        x, normal, _ = shelf.crops(16)
        p = R.look(R.cut(x).transpose(0, 1), kind == 2)[0]
        p = p - normal.transpose(0, 1)[:, :, None] * (kind == 2)[:, None, None, None]
        for k in range(3):
            if bool((kind == k).any()):
                rows[k].append(p[kind == k].flatten(0, 2)[::7])
    for k, r in enumerate(rows):
        if r:
            r = torch.cat(r)
            model.middle[k], s = r.mean(0), r.std(0)
            model.spread[k] = torch.where(s > 1e-4, s, 1.0)


def some_channels(channels: tuple[str, ...], rng: np.random.Generator, all_of_them: float) -> list[int]:
    """All channels, or a random selection with at least one brain channel, so that the reader learns to work with few
    electrodes.
    """
    if rng.random() < all_of_them:
        return list(range(len(channels)))
    while True:
        keep = np.flatnonzero(rng.random(len(channels)) < rng.uniform(0.15, 0.9))
        if any(R.PLACE[channels[i]][0] == 0 for i in keep):
            return keep.tolist()


def adam(groups, rate: float, decay: float = 0.05):
    """AdamW; groups: (share of the learning rate, parameters). Only matrices are pulled towards zero."""
    sets = [
        dict(params=ps, lr=rate * m, scale=m, weight_decay=w)
        for m, all_ in groups
        for w, ps in ((decay, [p for p in all_ if p.dim() > 1]), (0.0, [p for p in all_ if p.dim() <= 1]))
        if ps
    ]
    return torch.optim.AdamW(sets, betas=(0.9, 0.98), fused=sets[0]["params"][0].is_cuda)


def _rate(step: int, steps: int, warm: int) -> float:
    return min(1.0, (step + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))


class Pace:
    """Finds out after a few steps how many of them fit into the allowed time."""

    def __init__(self, first: int, most: int, minutes: float, device: str):
        self.first, self.most, self.minutes, self.device, self.t = first, most, minutes, device, 0.0

    def __call__(self, step: int, steps: int) -> int:
        if step == self.first + 20:
            self._wait()
            self.t = time.time()
        if step == self.first + 120 and self.first == 0:
            self._wait()
            pace = (time.time() - self.t) / 100
            steps = max(step + 2, int(min(self.most, 60 * self.minutes / pace)))
            say(f"{1 / pace:.1f} steps per second: {steps:,} steps")
        return steps

    def _wait(self) -> None:
        if self.device != "cpu":
            torch.cuda.synchronize()


def pretrain(
    files: list[Path],
    held_out: list[Path],
    out: Path,
    size: R.Size,
    device: str,
    minutes: float,
    most_steps: int,
    batch: int = 64,
    rate: float = 8e-4,
    gigabytes: float = 12,
    seed: int = 0,
) -> R.Reader:
    """Fills in hidden pieces of recordings. No label is read.

    The number of steps follows from the time that is allowed for it.
    """
    done, state = out / "reader.pt", out / "reader_unfinished.pt"
    if done.exists():
        return R.load(done, device)
    torch.manual_seed(seed)
    shelf, test = Shelf(files, device, gigabytes, seed), Shelf(held_out, device, 4, seed)
    channels = shelf.channels
    kind, area = R.places(channels, device)
    model = R.Reader(size).to(device)
    opt = adam([(1.0, list(model.parameters()))], rate)
    rng, dice = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    log, first, steps, used = [], 0, most_steps, 0.0
    if state.exists():
        s = torch.load(state, map_location=device, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        log, first, steps, used = s["log"], s["step"], s["steps"], s["used"]
        rng, dice = np.random.default_rng(seed + first), torch.Generator().manual_seed(seed + first)
        say(f"training without labels continues at step {first:,} of {steps:,}")
    else:
        measure_inputs(model, shelf, kind)
    fixed = [
        test.crops(min(16, batch))[:2]
        + R.hidden_pieces(min(16, batch), len(channels), PIECE, torch.Generator().manual_seed(i), device)
        for i in range(6)
    ]
    test.close()
    hours = sum(f.stat().st_size for f in files) / (len(channels) * 2 * R.RATE * 3600)
    say(
        f"{len(files)} recordings, about {hours:,.0f} hours, {sum(p.numel() for p in model.parameters()):,} weights,"
        f" {shelf.room} recordings in memory at a time"
    )

    def loss_of(x, normal, hide, judge, rows, shake=None):
        z, truth = numbers(model, x[:, rows], normal[:, rows], kind[rows], shake)
        with fast(device):
            guess = model.guess(model(z, kind[rows], area[rows], hide[:, rows]))
        # powers outside the range of a channel are always 0
        there = (model.spread[kind[rows]] != 1)[None, :, None].float()
        off = F.smooth_l1_loss(guess.float(), truth, reduction="none") * there
        judge = judge[:, rows]
        return (off.sum(-1) / there.sum(-1) * judge).sum() / judge.sum().clamp(min=1)

    def held() -> float:
        model.eval()
        with torch.no_grad():
            v = np.mean([loss_of(*f, list(range(len(channels)))).item() for f in fixed])
        model.train()
        return float(v)

    start, last, total, pace, step = time.time(), time.time(), 0.0, Pace(first, most_steps, minutes, device), first
    model.train()
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = rate * g["scale"] * _rate(step, steps, min(1000, steps // 10 + 1))
        x, normal, _ = shelf.crops(batch)
        hide, judge = R.hidden_pieces(batch, len(channels), PIECE, dice, device)
        loss = loss_of(x, normal, hide, judge, some_channels(channels, rng, 0.7))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total = 0.98 * total + 0.02 * loss.detach() if step > first else loss.detach()
        steps = pace(step, steps)
        step += 1
        if time.time() - last > 600 or step in (steps, first + 122):
            log.append(
                dict(
                    step=step,
                    minutes=round((used + time.time() - start) / 60, 1),
                    train=round(float(total), 4),
                    held_out=round(held(), 4),
                )
            )
            say(
                f"step {step:,} of {steps:,}: error on hidden pieces {log[-1]['train']:.4f}, on recordings not used"
                f" {log[-1]['held_out']:.4f}"
            )
            if not math.isfinite(log[-1]["train"]):
                raise RuntimeError("the training became unstable")
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    log=log,
                    step=step,
                    steps=steps,
                    used=used + time.time() - start,
                ),
                state.with_suffix(".part"),
            )
            state.with_suffix(".part").replace(state)
            last = time.time()
    shelf.close()
    R.save(model, done)
    (out / "reader.json").write_text(
        json.dumps(
            dict(
                log=log,
                steps=steps,
                batch=batch,
                recordings=len(files),
                hours=round(hours),
                weights=sum(p.numel() for p in model.parameters()),
            ),
            indent=1,
        )
    )
    state.unlink(missing_ok=True)
    return model.eval()


# ---- a whole recording at once ----


@torch.no_grad()
def averages(
    model: R.Reader,
    r: Recording,
    channels: tuple[str, ...],
    device: str,
    at_once: int = 24,
    x: torch.Tensor | None = None,
) -> torch.Tensor:
    """(epochs, 3, width): averages over each epoch for brain, eyes and muscle; five minutes at a time.

    NaN where there is no such channel.
    """
    kind, area = R.places(channels, device)
    x = torch.from_numpy(r.volts(channels)).to(device) if x is None else x
    n = x.shape[1] // 3000
    normal = usual_powers(x, kind == 2)[None]
    pieces = math.ceil(n / 10)
    x = F.pad(x[:, : n * 3000 + 100], (0, max(0, pieces * 30000 + 100 - min(x.shape[1], n * 3000 + 100))))
    x = torch.stack([x[:, i * 30000 : i * 30000 + 30100] for i in range(pieces)])
    out = []
    for part in x.split(at_once):
        z, _ = numbers(model, part, normal.expand(len(part), -1, -1), kind)
        with fast(device):
            h = model(z, kind, area)
        out.append(R.averages(h.float(), kind))
    return torch.cat(out).flatten(0, 1)[:n]


@torch.no_grad()
def along(night: R.Night, e: torch.Tensor, long: int = LONG, hop: int = 20) -> np.ndarray:
    """(epochs, groups, inputs) of a whole night
    -> (epochs, answers): logarithms of the chances, averaged over overlapping stretches.
    """
    n = len(e)
    starts = sorted({*range(0, max(1, n - long + 1), hop), max(0, n - long)})
    total, count = torch.zeros(n, night.answer.out_features, device=e.device), torch.zeros(n, 1, device=e.device)
    for part in (starts[i : i + 64] for i in range(0, len(starts), 64)):
        with fast(e.device):
            p = night(torch.stack([e[a : a + long] for a in part])).float().log_softmax(-1)
        for a, q in zip(part, p):
            total[a : a + long] += q
            count[a : a + long] += 1
    return (total / count).cpu().numpy()


class Judge(nn.Module):
    """The reader with an answer for every 30 seconds."""

    def __init__(self, reader: R.Reader, answers: int = 5):
        super().__init__()
        self.reader, self.night = reader, R.Night(reader.size.width, answers=answers)

    def answers(
        self, r: Recording, channels: tuple[str, ...], device: str, x: torch.Tensor | None = None
    ) -> np.ndarray:
        return along(self.night, averages(self.reader, r, channels, device, x=x))


# ---- training with labels ----


def lessons(shelf: Shelf, device: str, seed: int, batch: int, long: int = LONG) -> Callable:
    """Random stretches of labelled nights for the reader: some electrodes missing, sometimes electrode pairs, loudness
    a little changed.
    """
    rng, dice, pieces = np.random.default_rng(seed), torch.Generator().manual_seed(seed), long // 10

    def draw(m: Judge):
        pairs = shelf.pairs and rng.random() < 0.2
        names = tuple(PAIRS) if pairs else shelf.channels
        rows = some_channels(names, rng, 0.6)
        kind, area = R.places(tuple(names[i] for i in rows), device)
        x, normal, y = shelf.crops(batch, long, pairs)
        x = torch.stack([x[:, rows, i * 30000 : i * 30000 + 30100] for i in range(pieces)], 1).flatten(0, 1)
        z, _ = numbers(m.reader, x, normal[:, rows].repeat_interleave(pieces, 0), kind, dice)
        with fast(device):
            e = R.averages(m.reader(z, kind, area), kind)
            return m.night(e.view(batch, long, *e.shape[2:])), y

    return draw


def teach(
    m: nn.Module,
    groups: list,
    draw: Callable,
    weight: np.ndarray,
    device: str,
    steps: int,
    minutes: float,
    rate: float,
    decay: float,
    check: Callable | None,
    seed: int = 0,
) -> tuple[nn.Module, dict]:
    """Training with labels. A slowly moving average of the weights is what counts.

    With ``check`` the version that does best on the validation nights stays, without it the last one.
    """
    torch.manual_seed(seed)
    opt, w = adam(groups, rate, decay), torch.tensor(weight, dtype=torch.float32, device=device)
    slow, best, log, pace, step, start = (
        copy.deepcopy(m).eval(),
        None,
        [],
        Pace(0, steps, minutes, device),
        0,
        time.time(),
    )
    m.train()
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = rate * g["scale"] * _rate(step, steps, steps // 10 + 1)
        out, y = draw(m)
        loss = F.cross_entropy(out.float().flatten(0, 1), y.flatten(), weight=w, ignore_index=-1, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        keep = min(0.999, (step + 1) / (step + 10))
        with torch.no_grad():
            for a, b in zip(slow.parameters(), m.parameters()):
                if b.requires_grad:
                    a.lerp_(b, 1 - keep)
        steps = pace(step, steps)
        step += 1
        if check and step in {round(steps * q) for q in (0.4, 0.6, 0.8, 1.0)}:
            k = check(slow)
            log.append(
                dict(
                    step=step,
                    minutes=round((time.time() - start) / 60, 1),
                    error=round(float(loss.detach()), 4),
                    validation_kappa=round(k, 4),
                )
            )
            say(f"with labels, step {step:,} of {steps:,}: kappa on validation nights {k:.3f}")
            if best is None or k >= max(v["validation_kappa"] for v in log[:-1]):
                best = copy.deepcopy(slow.state_dict())
    if best is not None:
        slow.load_state_dict(best)
    return slow, dict(log=log, steps=steps)


def teach_reader(
    model: R.Reader,
    files: list[Path],
    labels: list[np.ndarray],
    device: str,
    steps: int,
    minutes: float,
    check: Callable | None,
    batch: int = 8,
    gigabytes: float = 12,
    seed: int = 0,
) -> tuple[Judge, dict]:
    shelf = Shelf(files, device, gigabytes, seed, pairs=True)
    torch.manual_seed(seed)
    m = Judge(copy.deepcopy(model)).to(device)
    out = teach(
        m,
        [(0.25, list(m.reader.parameters())), (1.0, list(m.night.parameters()))],
        lessons(shelf, device, seed, batch),
        weights(labels),
        device,
        steps,
        minutes,
        1e-3,
        0.05,
        check,
        seed,
    )
    shelf.close()
    return out
