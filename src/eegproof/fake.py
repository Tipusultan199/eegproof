"""Made-up recordings in the original file formats of all datasets, so that the whole study can be tried without a
download.

The signals are simple imitations: every sleep stage gets its typical waves. Results on them say nothing about real
sleep.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np

STAGES = ("W", "N1", "N2", "N3", "R")
# strength (uV) of waves at 1, 6, 10, 13.5 and 22 Hz in each stage, and of the chin muscle
WAVES = np.array([[6, 5, 16, 3, 6], [9, 12, 5, 3, 4], [22, 11, 4, 9, 3], [50, 12, 3, 5, 2], [8, 12, 4, 3, 3]], float)
CHIN = np.array([12, 6, 4, 3, 1.2])


def stages(epochs: int, rng: np.random.Generator) -> np.ndarray:
    """A short made-up night: wake, then cycles of light sleep, deep sleep and dreams."""
    y: list[int] = []
    while len(y) < epochs:
        for s, long in ((0, 4), (1, 3), (2, 9), (3, 7), (2, 4), (4, 7)):
            y += [s] * int(rng.integers(max(1, long - 2), long + 3))
    return np.array(y[:epochs])


def _wave(f: float, seconds: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    """A wave around f Hz whose strength comes and goes."""
    t = np.arange(seconds * rate) / rate
    phase = np.cumsum(np.interp(t, np.arange(seconds + 1), rng.normal(0, 0.8, seconds + 1))) / rate * 2 * np.pi * 0.5
    return np.sin(2 * np.pi * f * t + phase) * np.interp(
        t, np.arange(0, seconds + 1, 0.5), rng.uniform(0.2, 1.8, 2 * seconds + 2)[: len(np.arange(0, seconds + 1, 0.5))]
    )


def night(
    y: np.ndarray, rate: int, channels: tuple[str, ...], rng: np.random.Generator, loud: float = 1.0
) -> dict[str, np.ndarray]:
    """Microvolts for each channel: brain, "eye" and "chin"."""
    seconds = 30 * len(y)
    size = np.repeat(WAVES[y], 30 * rate, 0) * loud
    common = [_wave(f, seconds, rate, rng) for f in (1, 6, 10, 13.5, 22)]
    out = {}
    for c in channels:
        if c == "chin":
            x = np.repeat(CHIN[y], 30 * rate) * rng.standard_normal(seconds * rate)
        else:
            place = {"F": 1.0, "C": 0.9, "O": 0.7, "e": 0.8}.get(c[0], 0.8)
            x = sum(
                place * size[:, i] * (0.8 * w + 0.6 * _wave(f, seconds, rate, rng))
                for i, (f, w) in enumerate(zip((1, 6, 10, 13.5, 22), common))
            )
            x = x + rng.normal(0, 2, len(x))
            if c == "eye":
                x = x + np.repeat(np.array([25, 8, 0, 0, 30])[y], 30 * rate) * _wave(0.7, seconds, rate, rng)
        out[c] = x.astype(np.float32)
    return out


# ---- the file formats ----
def edf(
    signals: dict[str, tuple[np.ndarray, int]],
    notes: list[tuple[float, float, str]] | None = None,
    unit: str = "uV",
    record: int = 1,
) -> bytes:
    """An EDF file; with ``notes`` an EDF+ file that also has annotations."""
    seconds = min(len(x) // r for x, r in signals.values()) // record * record if signals else record
    n = seconds // record
    labels, rates = list(signals), [r for _, r in signals.values()]
    blocks = [
        np.round(np.clip(x[: seconds * r], -3200, 3200) * 10).astype("<i2").reshape(n, -1) for x, r in signals.values()
    ]
    if notes is not None:
        text = b"".join(f"+{a:g}\x15{d:g}\x14{t}\x14\x00".encode() for a, d, t in notes)
        size = (len(text) // n + 40) // 2 * 2
        rows, at = [], 0
        for i in range(n):
            head = f"+{i * record}\x14\x14\x00".encode()
            end = len(text) if i == n - 1 else at
            while i < n - 1 and end < len(text) and (nxt := text.index(b"\x14\x00", end) + 2) - at + len(head) <= size:
                end = nxt
            row, at = head + text[at:end], end
            rows.append(row)
        size = max(size, max(map(len, rows)) + 2) // 2 * 2
        blocks.append(np.frombuffer(b"".join(r.ljust(size, b"\0") for r in rows), "<i2").reshape(n, -1))
        labels.append("EDF Annotations")
        rates.append(blocks[-1].shape[1] // record)
    k = len(labels)
    pad = lambda v, w: str(v).ljust(w)[:w].encode()
    head = (
        pad(0, 8)
        + pad("X", 80)
        + pad("X", 80)
        + b"01.01.0101.01.01"
        + pad(256 * (k + 1), 8)
        + pad("EDF+C" if notes is not None else "", 44)
        + pad(n, 8)
        + pad(record, 8)
        + pad(k, 4)
    )
    for values, w in (
        (labels, 16),
        ([""] * k, 80),
        ([unit] * k, 8),
        ([-3276.8] * k, 8),
        ([3276.7] * k, 8),
        ([-32768] * k, 8),
        ([32767] * k, 8),
        ([""] * k, 80),
        ([b.shape[1] for b in blocks], 8),
        ([""] * k, 32),
    ):
        head += b"".join(pad(v, w) for v in values)
    return head + np.concatenate(blocks, 1).astype("<i2").tobytes()


def wfdb_notes(marks: list[tuple[int, str]]) -> bytes:
    """Annotations in the MIT format of the Challenge: jumps in time, then a note with text."""
    out, last = b"", 0
    for at, text in marks:
        step, last = at - last, at
        if step > 1023:
            raw = step.to_bytes(4, "little", signed=True)
            out += (59 << 10).to_bytes(2, "little") + raw[2:] + raw[:2]
            step = 0
        out += (22 << 10 | step).to_bytes(2, "little")
        raw = text.encode() + b"\0"
        out += (63 << 10 | len(raw)).to_bytes(2, "little") + raw + b"\0" * (len(raw) % 2)
    return out + b"\0\0"


def _csv(rows: list[dict], delimiter: str = ",") -> str:
    f = io.StringIO()
    w = csv.DictWriter(
        f, list(rows[0]) if rows else ["start_sample", "end_sample"], delimiter=delimiter, lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


# ---- one function for each dataset ----
def challenge(root: Path, labelled: int, unlabelled: int, epochs: int, rng) -> None:
    from .sources import Challenge

    names = {
        "training": [f"tr99-{i:04d}" for i in range(labelled)],
        "test": [f"te99-{i:04d}" for i in range(unlabelled)],
    }
    wanted = {v: "eye" if k == "E1" else k for k, v in Challenge.wanted.items()} | {"ABD": "chin"}
    for part, people in names.items():
        _write(root / part / "RECORDS", "".join(f"{p}/\n" for p in people))
        for p in people:
            y = stages(epochs + int(rng.integers(0, 10)), rng)
            x = night(y, 200, tuple(dict.fromkeys(wanted.values())), rng, rng.uniform(0.8, 1.25))
            rows = [f"{p}.mat 16+24 {10 if 'Chin' in w else 5}/uV 16 0 0 0 0 {w}" for w in wanted]
            raw = np.stack([np.round(x[c] * (10 if "Chin" in w else 5)) for w, c in wanted.items()], 1).astype("<i2")
            _write(root / part / p / f"{p}.hea", "\n".join([f"{p} {len(rows)} 200 {len(raw)}", *rows]) + "\n")
            _write(root / part / p / f"{p}.mat", b"\0" * 24 + raw.tobytes())
            change = np.flatnonzero(np.diff(y, prepend=-1))
            if part == "training":
                _write(
                    root / part / p / f"{p}.arousal",
                    wfdb_notes(
                        sorted(
                            [(int(e) * 6000, STAGES[y[e]]) for e in change] + [(9000, "(arousal"), (10500, "arousal)")]
                        )
                    ),
                )


def hmc(root: Path, people: int, epochs: int, rng) -> None:
    from .sources import Haaglanden

    names = [f"SN{i:03d}" for i in range(1, people + 1)]
    _write(root / "RECORDS", "".join(f"recordings/{n}.edf\n" for n in names))
    for n in names:
        y = stages(epochs, rng)
        x = night(y, 256, ("F4", "C3", "C4", "O2", "eye", "chin"), rng)
        _write(
            root / "recordings" / f"{n}.edf",
            edf({w: (x["eye" if c == "E1" else c], 256) for c, w in Haaglanden.wanted.items()}),
        )
        rows = ["Date, Time, Recording onset, Duration, Annotation, Linked channel"] + [
            f"2001-01-01, 23:00:00, {30 * i}, 30, Sleep stage {STAGES[s]}, EEG F4-M1" for i, s in enumerate(y)
        ]
        _write(root / "recordings" / f"{n}_sleepscoring.txt", "\n".join(rows) + "\n")


def boas(root: Path, nights_: int, epochs: int, rng) -> None:
    from .sources import Bitbrain

    names = [f"sub-{i}" for i in range(1, nights_ + 1)]
    _write(root / "participants.tsv", _csv([dict(participant_id=n, pid=i // 2 + 1) for i, n in enumerate(names)], "\t"))
    for n in names:
        y = stages(epochs, rng)
        x = night(y, 256, (*Bitbrain.lab, "AF7", "AF8"), rng)
        where = root / n / "eeg"
        for kind, wanted in (("psg", Bitbrain.lab), ("headband", Bitbrain.band)):
            _write(where / f"{n}_task-Sleep_acq-{kind}_eeg.edf", edf({w: (x[c], 256) for c, w in wanted.items()}))
        _write(
            where / f"{n}_task-Sleep_acq-psg_events.tsv",
            _csv([dict(onset=30 * i, duration=30, stage_hum=int(s) if i % 25 else 8) for i, s in enumerate(y)], "\t"),
        )


def dod(root: Path, people: int, epochs: int, rng) -> None:
    import h5py

    marks = io.BytesIO()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=marks, mode="w:gz") as tar:
        for part in ("dodh", "dodo"):
            with zipfile.ZipFile(root / f"{part}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for i in range(people):
                    y, name, raw = stages(epochs, rng), f"{part}-{i}", io.BytesIO()
                    x = night(y, 250, ("F3", "F4", "C3", "C4", "O1", "O2", "chin"), rng)
                    # C4 was not recorded
                    eeg = {
                        "F3_M2": x["F3"],
                        "F4_M1": x["F4"],
                        "C3_M2": x["C3"],
                        "F3_O1": x["F3"] - x["O1"],
                        "F4_O2": x["F4"] - x["O2"],
                    }
                    if part == "dodo":
                        eeg = {
                            "F3_M2": x["F3"],
                            "C3_M2": x["C3"],
                            "C4_M1": x["C4"],
                            "O1_M2": x["O1"],
                            "O2_M1": x["O2"],
                            "F4_O2": x["F4"] - x["O2"],
                        }
                    with h5py.File(raw, "w") as f:
                        f["hypnogram"] = y
                        for c, v in eeg.items():
                            f[f"signals/eeg/{c}"] = v
                        f["signals/emg/EMG"] = x["chin"]
                    z.writestr(f"{part}/{name}.h5", raw.getvalue())
                    # the experts scored more than the file holds: some time before it (not all of them) and after it
                    before = 9 if part == "dodo" else 0
                    for e in range(1, 6):
                        vote = np.where(rng.random(len(y)) < 0.15, rng.integers(-1, 5, len(y)), y).tolist()
                        vote = [-1 if e > 1 else 0] * before + vote + [0] * 4
                        info = tarfile.TarInfo(f"repo/scorers/{part}/scorer_{e}/{name}.json")
                        data = json.dumps(vote).encode()
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
                if part == "dodo":
                    z.writestr("dodo/without-marks.h5", b"nobody scored this one")
    _write(root / "marks.tar.gz", marks.getvalue())


def sleepedf(root: Path, nights_: int, epochs: int, rng) -> None:
    from .sources import SleepEdf

    listed = []
    for i in range(nights_):
        name, y = f"SC4{i // 2:02d}{i % 2 + 1}E0", stages(epochs, rng)
        x = night(y, 100, ("F3", "C3", "O1"), rng)
        two = {"Fpz": x["F3"] - x["C3"], "Oz": x["C3"] - x["O1"]}
        _write(root / "sleep-cassette" / f"{name}-PSG.edf", edf({w: (two[c], 100) for c, w in SleepEdf.wanted.items()}))
        words = {0: "Sleep stage W", 1: "Sleep stage 1", 2: "Sleep stage 2", 3: "Sleep stage 4", 4: "Sleep stage R"}
        change = np.append(np.flatnonzero(np.diff(y, prepend=-1)), len(y))
        _write(
            root / "sleep-cassette" / f"{name[:7]}C-Hypnogram.edf",
            edf({}, [(30.0 * a, 30.0 * (b - a), words[y[a]]) for a, b in zip(change[:-1], change[1:])]),
        )
        listed += [f"{name}-PSG.edf", f"{name[:7]}C-Hypnogram.edf"]
    _write(root / "SHA256SUMS.txt", "".join(f"{'0' * 64} sleep-cassette/{f}\n" for f in listed))


def prefsleep(file: Path, nights_: int, epochs: int, rng) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as z:
        rows = []
        for i in range(nights_):
            name, y = f"night{i + 1}", stages(epochs, rng)
            a = int(np.flatnonzero(y == 2)[0])
            y[a : a + 6] = 2
            x = night(y, 256, ("F3",), rng)["F3"]
            marks = []
            # spindles: one second at 13 Hz, in and out
            for s in np.sort(rng.uniform(30 * a + 1, 30 * (a + 6) - 2, 14)):
                k = int(s * 256)
                x[k : k + 256] += (60 * np.hanning(256) * np.sin(2 * np.pi * 13 * np.arange(256) / 256)).astype(
                    np.float32
                )
                marks.append(dict(start_sample=k + 1, end_sample=k + 256))
            rows.append(dict(recording_id=name, scored_channel_label="F7-Fpz"))
            z.writestr(f"eeg/{name}.edf", edf({"F7-Fpz": (x, 256)}))
            z.writestr(
                f"annotations/sleep_stages/{name}_sleep_stages.csv",
                _csv([dict(epoch=e + 1, sleep_stage=[0, 1, 2, 3, 5][s]) for e, s in enumerate(y)]),
            )
            z.writestr(
                f"annotations/spindles/n2_segments/{name}_n2_segments.csv",
                _csv([dict(start_sample=30 * a * 256 + 1, end_sample=30 * (a + 6) * 256)]),
            )
            for who, part in (("at", marks), ("js", marks[::2])):
                z.writestr(f"annotations/spindles/events/{name}_spindles_{who}.csv", _csv(part))
        z.writestr("metadata/recordings.csv", _csv(rows))


def newborn(root: Path, hours: int, epochs: int, rng) -> None:
    from .sources import Newborn

    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(root / "EDF_format.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(hours):
            grade, name = i % 4 + 1, f"ID{i // 2 + 1:02d}_epoch{i % 2 + 1}"
            x = night(np.full(epochs, 2), 200, Newborn.channels, rng, [1.5, 0.9, 0.5, 0.1][grade - 1])
            z.writestr(f"EDF_format/{name}.edf", edf({c: (v, 200) for c, v in x.items()}))
            rows.append(dict(file_ID=name, baby_ID=f"ID{i // 2 + 1:02d}", grade=grade))
    _write(root / "eeg_grades.csv", _csv(rows))


def eegmat(root: Path, people: int, rng) -> None:
    from .sources import Arithmetic

    for i in range(people):
        for k in (1, 2):
            x = night(np.full(2, 0 if k == 1 else 1), 500, Arithmetic.channels, rng)
            _write(root / f"Subject{i:02d}_{k}.edf", edf({f"EEG {c}": (v, 500) for c, v in x.items()}))


def everything(
    root: Path, few: int = 2, epochs: int = 40, seed: int = 0, labelled: int = 10, unlabelled: int = 6
) -> list[str]:
    """A folder with all datasets in small.

    Returns the names of the sources that could be made (Dreem's files need h5py).
    """
    rng = np.random.default_rng(seed)
    challenge(root / "challenge", labelled, unlabelled, epochs, rng)
    hmc(root / "hmc", few, epochs, rng)
    boas(root / "boas", few, epochs, rng)
    sleepedf(root / "sleepedf", few, epochs, rng)
    prefsleep(root / "prefsleep" / "prefSLEEP-8.zip", few, epochs, rng)
    newborn(root / "newborn", 16, 6, rng)
    eegmat(root / "eegmat", 9, rng)
    made = ["challenge", "hmc", "boas", "sleepedf", "prefsleep", "newborn", "eegmat"]
    try:
        dod(root / "dod", 1, epochs, rng)
        made.append("dod")
    except ImportError:
        pass
    return made


# ---- the whole study in small ----
SMALL = dict(
    test=2,
    check=2,
    size=dict(width=32, blocks=1, heads=2, wide=2),
    pretrain_minutes=0.2,
    pretrain_steps=6,
    pretrain_batch=2,
    gigabytes=0.2,
    seeds=1,
    teach_minutes=0.5,
    teach_steps=6,
    teach_batch=2,
    probe_steps=60,
    braincodes_minutes=0.5,
    braincodes_steps=2,
    keep=30,
    smooth=[0.1, 0.3],
    card_steps=60,
    curve={3: 1},
    curve_minutes=0.5,
    attacked=2,
    disturbed=1,
)


def tour(where: Path, braincodes: bool = False, few: int = 1) -> None:
    """Makes recordings, runs every stage of the study on them, and builds the demo page.

    It shows that the program works; the numbers mean nothing.
    """
    import yaml

    from . import cli, demo

    where = where.resolve()
    note = where / "recordings" / "made.txt"
    if not note.exists():
        made = everything(where / "recordings", few)
        note.write_text("\n".join(made))
    settings = dict(
        name="try",
        sources=note.read_text().split(),
        roots=(where / "recordings").as_posix(),
        braincodes_seeds=int(braincodes),
        **SMALL,
    )
    (where / "try.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    cli.main(
        [
            "run",
            "-c",
            str(where / "try.yaml"),
            "--data",
            str(where / "data"),
            "--out",
            str(where / "results"),
            "--zip",
            str(where / "results.zip"),
        ]
    )
    demo.build(
        where / "results" / "demo_clip.npz",
        where / "demo.html",
        "Made-up signals: this page only shows how the program works.",
    )
    print(
        "\nThis was a test with made-up signals; its numbers mean nothing.\n  tables    "
        f" {where / 'results' / 'RESULTS.md'}\n  demo page  {where / 'demo.html'}"
    )
