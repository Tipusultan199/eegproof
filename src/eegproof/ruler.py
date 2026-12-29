"""The ruler: measures two seconds of one channel in microvolts and hertz. Plain NumPy, nothing in it is learned.

Signals come in at 100 Hz, in microvolts. Every measurement looks at its own two seconds only, after the straight line
through them is removed. Brain and eye channels are measured between 0.5 and 30 Hz, the chin muscle between 10 and 45
Hz, because these are the ranges that every sleep laboratory keeps.
"""

from __future__ import annotations

import numpy as np

RATE, WINDOW, STEP = 100, 200, 100  # samples per second, per window, and between two windows
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30.5)}
# key -> (unit, short name, what it is)
BRAIN = {
    "height": ("uV", "height of the signal", "highest minus lowest point"),
    "quiet": ("uV", "height in the calmest half second", "highest minus lowest point of the calmest half second"),
    "slow": ("uV", "slow-wave height", "height of the waves at 0.5-2 Hz"),
    "line": ("uV/s", "line length", "length of the drawn line, up and down"),
    "jump": ("uV", "jump", "largest change within 0.05 s"),
    "spindle": ("uV", "spindle height", "height of the strongest half second at 11-16 Hz"),
    "rhythm": ("uV", "alpha height", "height of the strongest half second at 7.5-11 Hz"),
    "delta": ("uV", "delta strength", "strength at 0.5-4 Hz"),
    "theta": ("uV", "theta strength", "strength at 4-8 Hz"),
    "alpha": ("uV", "alpha strength", "strength at 8-12 Hz"),
    "sigma": ("uV", "sigma strength", "strength at 12-16 Hz"),
    "beta": ("uV", "beta strength", "strength at 16-30 Hz"),
    "delta share": ("%", "delta share", "share of the power at 0.5-4 Hz"),
    "theta share": ("%", "theta share", "share of the power at 4-8 Hz"),
    "alpha share": ("%", "alpha share", "share of the power at 8-12 Hz"),
    "sigma share": ("%", "sigma share", "share of the power at 12-16 Hz"),
    "beta share": ("%", "beta share", "share of the power at 16-30 Hz"),
    "slow part": ("%", "slow-wave part", "height of the slow waves, as a share of the whole height"),
    "spindle part": ("%", "spindle part", "height at 11-16 Hz, as a share of the whole height"),
    "peak": ("Hz", "main frequency", "frequency that stands out most (3-30 Hz)"),
    "clear": ("dB", "clearness of the main frequency", "how far that frequency stands out"),
}
MUSCLE = {
    "tone": ("uV", "muscle tone", "highest minus lowest point of the chin muscle at 10-45 Hz"),
    "calm": ("uV", "muscle tone in the calmest half second", "highest minus lowest point of the calmest half second"),
    "buzz": ("uV/s", "muscle line length", "length of the drawn line, up and down"),
    "low": ("uV", "muscle strength at 16-30 Hz", "strength at 16-30 Hz"),
    "high": ("uV", "muscle strength at 30-45 Hz", "strength at 30-45 Hz"),
}
FOLLOW = {
    "follow": ("r", "eyes move like the front", "correlation of the eye channel with the front of the head (-1 to 1)")
}
_all = BRAIN | MUSCLE | FOLLOW
UNIT, LABEL, MEANING = ({k: v[i] for k, v in _all.items()} for i in range(3))
# these change when the amplifier is set too high or too low
SCALES = {k for k, u in UNIT.items() if u.startswith("uV")}

_f = np.fft.rfftfreq(WINDOW, 1 / RATE)
_t = (np.arange(WINDOW) - (WINDOW - 1) / 2).astype(np.float32)
_hann = np.hanning(WINDOW).astype(np.float32)
_density = 2 / float(RATE * (_hann**2).sum())  # squared spectrum -> uV^2 per Hz


def _pass(lo: float, hi: float) -> np.ndarray:
    return ((_f >= lo) & (_f <= hi)).astype(np.float32)


_brain, _slow, _spindle, _rhythm, _muscle = _pass(0.5, 30), _pass(0.5, 2), _pass(11, 16), _pass(7.5, 11), _pass(10, 45)
_seen = (_f >= 3) & (_f <= 30)
_lf = np.log10(_f[_seen]).astype(np.float32)
_lf -= _lf.mean()


def windows(x: np.ndarray) -> np.ndarray:
    """(..., samples) -> (..., seconds - 1, 200): two seconds long, one starts every second."""
    return np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=-1)[..., ::STEP, :]


def level(w: np.ndarray) -> np.ndarray:
    """Takes the straight line out of every window."""
    w = np.asarray(w, np.float32)
    w = w - w.mean(-1, keepdims=True)
    return w - (w @ _t)[..., None] * (_t / float(_t @ _t))


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, and 0 where nothing was recorded. Ratios do not change with the amplifier."""
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape, np.float32), where=b > 1e-9)


def _height(y: np.ndarray) -> np.ndarray:
    return y.max(-1) - y.min(-1)


def _calmest(y: np.ndarray) -> np.ndarray:
    """Height of the calmest of the seven half seconds that start every quarter of a second."""
    return np.stack([_height(y[..., i : i + 50]) for i in range(0, WINDOW - 49, 25)], -1).min(-1)


def _burst(F: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Height that a steady wave would have if it were as strong as the strongest half second in this band."""
    s = np.fft.irfft(F * band, WINDOW, axis=-1).astype(np.float32) ** 2
    q = np.cumsum(np.concatenate([np.zeros((*s.shape[:-1], 1), np.float32), s], -1), -1, dtype=np.float64)
    return np.sqrt(8 * np.maximum((q[..., 50::10] - q[..., :-50:10]).max(-1), 0) / 50)


def _power(w: np.ndarray) -> np.ndarray:
    G = np.fft.rfft(w * _hann, axis=-1)
    return (G.real**2 + G.imag**2) * _density


def brain(w: np.ndarray) -> np.ndarray:
    """(..., 200) microvolts of brain or eye channels -> (..., 21) in the order of BRAIN."""
    w = level(w)
    F = np.fft.rfft(w, axis=-1)
    y = np.fft.irfft(F * _brain, WINDOW, axis=-1)
    height, slow, spindle = _height(y), _height(np.fft.irfft(F * _slow, WINDOW, axis=-1)), _burst(F, _spindle)
    p = _power(w)
    band = np.stack([p[..., (_f >= lo) & (_f < hi)].sum(-1) / 2 for lo, hi in BANDS.values()], -1)
    share = 100 * _ratio(band, band.sum(-1, keepdims=True))
    db = 10 * np.log10(_ratio(p[..., _seen], p.mean(-1, keepdims=True)) + 1e-4)
    db = db - db.mean(-1, keepdims=True)
    db = db - (db @ _lf)[..., None] * (_lf / float(_lf @ _lf))  # without the general fall towards high frequencies
    top = db.argmax(-1)
    return np.concatenate(
        [
            np.stack(
                [
                    height,
                    _calmest(y),
                    slow,
                    np.abs(np.diff(y, axis=-1)).sum(-1) / 2,
                    np.abs(y[..., 5:] - y[..., :-5]).max(-1),
                    spindle,
                    _burst(F, _rhythm),
                ],
                -1,
            ),
            np.sqrt(band),
            share,
            np.stack(
                [
                    100 * _ratio(slow, height),
                    100 * _ratio(spindle, height),
                    _f[_seen][top],
                    np.take_along_axis(db, top[..., None], -1)[..., 0],
                ],
                -1,
            ),
        ],
        -1,
    ).astype(np.float32)


def muscle(w: np.ndarray) -> np.ndarray:
    """(..., 200) microvolts of the chin muscle -> (..., 5) in the order of MUSCLE."""
    w = level(w)
    y = np.fft.irfft(np.fft.rfft(w, axis=-1) * _muscle, WINDOW, axis=-1)
    p = _power(w)
    lo, hi = p[..., (_f >= 16) & (_f <= 30)].sum(-1) / 2, p[..., (_f > 30) & (_f <= 45)].sum(-1) / 2
    return np.stack(
        [_height(y), _calmest(y), np.abs(np.diff(y, axis=-1)).sum(-1) / 2, np.sqrt(lo), np.sqrt(hi)], -1
    ).astype(np.float32)


def follow(eye: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Correlation of the eye channel with the front of the head within each window (0.5-30 Hz)."""
    a, b = (np.fft.rfft(level(v), axis=-1)[..., 1:61] for v in (eye, front))
    ab, aa, bb = (a * b.conj()).real.sum(-1), (np.abs(a) ** 2).sum(-1), (np.abs(b) ** 2).sum(-1)
    return _ratio(ab, np.sqrt(aa * bb))
