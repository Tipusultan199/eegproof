"""The reader: a transformer for sleep recordings with any set of electrodes.

It is first trained without labels, to fill in hidden pieces.

Two seconds of one channel (a new piece starts every second) become 438 numbers in physical units: power at 0.5-20 Hz,
power in seven half-second pieces, the shape of the slow waves, and how the powers differ from what is usual for this
channel in this recording.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

RATE, WINDOW, STEP = 100, 200, 100
LOW, SHORT, SHAPE = 40, 7 * 22, 50  # numbers for: 0.5-20 Hz, half-second pieces at 2-44 Hz, slow wave form
POWERS = LOW + SHORT
INPUTS = 2 * POWERS + SHAPE
KIND = {"brain": 0, "eye": 1, "muscle": 2}
# electrode -> (kind of signal, area of the head)
PLACE = {
    "F3": (0, 0),
    "F4": (0, 0),
    "AF7": (0, 0),
    "AF8": (0, 0),
    "Fpz": (0, 0),
    "C3": (0, 1),
    "C4": (0, 1),
    "O1": (0, 2),
    "O2": (0, 2),
    "Oz": (0, 2),
    "E1": (1, 3),
    "chin": (2, 4),
}


@dataclass
class Size:
    width: int = 256
    blocks: int = 5
    heads: int = 8
    wide: int = 3  # inner width of the feed-forward part, times the width


def cut(x: torch.Tensor) -> torch.Tensor:
    """(..., samples) -> (..., seconds - 1, 200)"""
    return x.unfold(-1, WINDOW, STEP)


def look(w: torch.Tensor, muscle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(channels, ..., 200) microvolts
    -> powers (channels, ..., 194) as logarithms, and slow wave form (channels, ..., 50).

    Brain and eye channels keep 0.5-30 Hz and muscle channels 10-45 Hz, like the ruler, because every laboratory records
    these ranges. ``muscle`` says for every channel (first axis) which of the two it is.
    """
    t = torch.arange(WINDOW, device=w.device, dtype=w.dtype) - (WINDOW - 1) / 2
    w = w - w.mean(-1, keepdim=True)
    w = w - (w @ t)[..., None] * (t / (t @ t))
    long, short = torch.hann_window(WINDOW, False, device=w.device), torch.hann_window(50, False, device=w.device)
    whole = torch.fft.rfft(w, dim=-1)
    low = torch.fft.rfft(w * long, dim=-1)[..., 1 : LOW + 1].abs().square() * (2 / (RATE * long.square().sum()))
    pieces = torch.fft.rfft(w.unfold(-1, 50, 25) * short, dim=-1)[..., 1:23].abs().square() * (
        2 / (RATE * short.square().sum())
    )
    powers = torch.cat([torch.log10(low + 1e-2), torch.log10(pieces + 1e-2).flatten(-2)], -1)
    keep = torch.zeros(2, POWERS, device=w.device)
    f_low, f_short = torch.arange(1, LOW + 1, device=w.device) / 2, (torch.arange(1, 23, device=w.device) * 2).repeat(7)
    f = torch.cat([f_low, f_short])
    keep[0], keep[1] = (f <= 30).float(), (f >= 10).float()
    row = muscle.long().view(-1, *[1] * (powers.dim() - 2))
    powers = powers * keep[row]
    slow = (torch.fft.rfftfreq(WINDOW, 1 / RATE, device=w.device) <= 8).float()
    shape = torch.asinh(torch.fft.irfft(whole * slow, WINDOW, dim=-1)[..., 2::4] / 20)
    return powers, shape * (1 - muscle.float().view(-1, *[1] * (shape.dim() - 1)))


def _turn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ask, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, clock: bool) -> torch.Tensor:
        n, t, d = x.shape
        q, k, v = self.ask(x).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if clock:  # turns queries and keys by an angle that grows with time, so attention sees distances in time
            speed = 10000 ** (-torch.arange(0, d // self.heads, 2, device=x.device).float() / (d // self.heads))
            angle = torch.outer(torch.arange(t, device=x.device).float(), speed)
            cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
            q, k = _turn(q, cos, sin), _turn(k, cos, sin)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))


class Block(nn.Module):
    """First every channel looks along time, then all channels look at each other, then each piece by itself."""

    def __init__(self, s: Size):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(s.width) for _ in range(3))
        self.time, self.across = Attention(s.width, s.heads), Attention(s.width, s.heads)
        self.think = nn.Sequential(
            nn.Linear(s.width, s.wide * s.width), nn.GELU(), nn.Linear(s.wide * s.width, s.width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, d = x.shape
        x = x + self.time(self.norms[0](x).reshape(n * c, t, d), True).view(n, c, t, d)
        x = x + self.across(self.norms[1](x).transpose(1, 2).reshape(n * t, c, d), False).view(n, t, c, d).transpose(
            1, 2
        )
        return x + self.think(self.norms[2](x))


class Reader(nn.Module):
    def __init__(self, size: Size | None = None):
        super().__init__()
        self.size = s = size or Size()
        self.enter = nn.Sequential(nn.Linear(INPUTS, 2 * s.width), nn.GELU(), nn.Linear(2 * s.width, s.width))
        self.kind, self.area = nn.Embedding(3, s.width), nn.Embedding(5, s.width)
        self.hidden = nn.Parameter(torch.zeros(s.width))
        self.blocks = nn.ModuleList(Block(s) for _ in range(s.blocks))
        self.norm, self.guess = nn.LayerNorm(s.width), nn.Linear(s.width, POWERS)
        for e in (self.kind, self.area):
            nn.init.normal_(e.weight, std=0.02)
        # average and spread of the inputs for each kind of signal, taken once from training recordings
        self.register_buffer("middle", torch.zeros(3, POWERS))
        self.register_buffer("spread", torch.ones(3, POWERS))

    def numbers(
        self, powers: torch.Tensor, shape: torch.Tensor, normal: torch.Tensor, kind: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Input numbers (recordings, channels, windows, 438) and, for the training without labels, the numbers to fill
        in.

        The loudness of the chin muscle depends on how the electrodes are glued on, so it only counts relative to its
        usual level.
        """
        m, s = self.middle[kind][None, :, None], self.spread[kind][None, :, None]
        powers = powers - normal[:, :, None] * (kind == 2)[None, :, None, None]
        normal = normal * (kind != 2)[None, :, None]
        z = ((powers - m) / s).clamp(-6, 6)
        return torch.cat([z, ((powers - normal[:, :, None]) / s).clamp(-6, 6), shape], -1), z

    def forward(
        self, numbers: torch.Tensor, kind: torch.Tensor, area: torch.Tensor, hide: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.enter(numbers)
        if hide is not None:
            h = torch.where(hide[..., None], self.hidden.to(h.dtype), h)
        h = h + (self.kind(kind) + self.area(area))[None, :, None]
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


def places(channels: tuple[str, ...], device) -> tuple[torch.Tensor, torch.Tensor]:
    kind, area = zip(*(PLACE[c] for c in channels))
    return torch.tensor(kind, device=device), torch.tensor(area, device=device)


def hidden_pieces(
    n: int, c: int, t: int, rng: torch.Generator, device, together: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hides blocks of 4 to 16 seconds, 40 to 60 % of the time; half the recordings in all channels at once, the others
    in each channel alone.

    Returns what is hidden, and what can be judged: pieces that share no sample with a visible one (they overlap by one
    second).
    """
    share = torch.empty(n, c, 1).uniform_(0.4, 0.6, generator=rng)
    # starts of blocks are drawn so that the wanted share is hidden on average: 1 - (1 - p)^(mean length) = share
    p = 1 - (1 - share) ** (1 / 10)
    start = torch.rand(n, c, t + 16, generator=rng) < p
    length = torch.randint(4, 17, (n, c, t + 16), generator=rng)
    end = torch.where(start, torch.arange(t + 16) + length, 0).cummax(-1).values
    hide = (torch.arange(t + 16) < end)[..., 16:]
    all_at_once = torch.rand(n, 1, 1, generator=rng) < together
    hide = torch.where(all_at_once, hide[:, :1], hide)
    judge = hide.clone()
    judge[..., 1:] &= hide[..., :-1]
    judge[..., :-1] &= hide[..., 1:]
    return hide.to(device, non_blocking=True), judge.to(device, non_blocking=True)


def averages(h: torch.Tensor, group: torch.Tensor, groups: int = 3) -> torch.Tensor:
    """(recordings, channels, windows, width), 30 windows per epoch
    -> (recordings, epochs, groups, width): averages over each epoch and over the channels of each group (brain, eyes,
    muscle). A group without a channel is NaN.
    """
    n, c, t, d = h.shape
    e = h.view(n, c, t // 30, 30, d)[:, :, :, :29].mean(3)  # the last window of an epoch reaches into the next one
    return torch.stack(
        [
            e[:, group == k].mean(1) if bool((group == k).any()) else e.new_full((n, t // 30, d), float("nan"))
            for k in range(groups)
        ],
        2,
    )


class Night(nn.Module):
    """A small transformer along the night: from the averages of each 30 seconds to an answer.

    It sits on top of either foundation model.
    """

    def __init__(
        self,
        inputs: int,
        groups: int = 3,
        width: int = 256,
        heads: int = 8,
        answers: int = 5,
        blocks: int = 2,
        drop: float = 0.1,
    ):
        super().__init__()
        self.none = nn.Parameter(torch.zeros(groups, inputs))  # stands in for a group without a channel
        self.enter = nn.Linear(groups * inputs, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2 * blocks))
        self.time = nn.ModuleList(Attention(width, heads) for _ in range(blocks))
        self.think = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))
            for _ in range(blocks)
        )
        self.drop, self.norm, self.answer = nn.Dropout(drop), nn.LayerNorm(width), nn.Linear(width, answers)

    def forward(self, e: torch.Tensor) -> torch.Tensor:  # (recordings, epochs, groups, inputs)
        x = self.drop(self.enter(torch.where(e.isnan(), self.none.to(e.dtype), e).flatten(2)))
        for i, (time, think) in enumerate(zip(self.time, self.think)):
            x = x + self.drop(time(self.norms[2 * i](x), True))
            x = x + self.drop(think(self.norms[2 * i + 1](x)))
        return self.answer(self.norm(x))


def save(model: Reader, path, **more) -> None:
    torch.save(
        dict(
            size=asdict(model.size),
            weights={
                k: v.half() if v.is_floating_point() and k not in ("middle", "spread") else v
                for k, v in model.state_dict().items()
            },
            **more,
        ),
        path,
    )


def load(path, device="cpu") -> Reader:
    d = torch.load(path, map_location="cpu", weights_only=True)
    m = Reader(Size(**d["size"]))
    m.load_state_dict({k: v.float() for k, v in d["weights"].items()})
    return m.to(device)
