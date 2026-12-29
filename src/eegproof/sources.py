"""The open datasets: where they are and how each one becomes a Recording (microvolts, 100 Hz, one label per 30
seconds).

Every source is a class with ``items()``, the list of its recordings, and ``read(item)``. No account or signed agreement
is needed for any of them. ``root`` is a web address, or a folder with the same files (the tests use that).
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
from functools import cached_property
from pathlib import Path

import numpy as np

from .edf import Edf
from .signals import RATE, Recording, pack, to_100hz
from .web import fetch, member, members

STAGES = ("W", "N1", "N2", "N3", "R")
PHYSIONET, ZENODO = "https://physionet-open.s3.amazonaws.com", "https://zenodo.org/api/records"


def _table(raw: bytes, delimiter: str = ",") -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=delimiter))


def _epochs(seconds: float, spans: list[tuple[float, float, int]]) -> np.ndarray:
    """(start, end, stage) in seconds -> one stage for each full 30 seconds."""
    y = np.full(int(seconds // 30), -1, np.int8)
    for start, end, stage in spans:
        y[max(0, round(start / 30)) : max(0, round(end / 30))] = stage
    return y


def first_mark(own: np.ndarray, marks: np.ndarray) -> int:
    """Which mark of the experts belongs to the first epoch of a file that holds only a part of the recording?

    ``own``: the stages that the file itself has, one for each of its epochs; ``marks``: (experts, epochs of the whole
    recording), -1 where nobody scored. The file's list is moved along the marks to the place where they agree best.
    This place has to be clear, or the recording cannot be used.
    """
    n, fits = len(own), []
    for first in range(marks.shape[1] - n + 1):
        part = marks[:, first : first + n]
        scored = (part >= 0) & (own >= 0)
        fits.append(((part == own) & scored).sum() / max(scored.sum(), n))
    best = int(np.argmax(fits))
    elsewhere = [f for i, f in enumerate(fits) if abs(i - best) > 10]
    if fits[best] < 0.65 or fits[best] - max(elsewhere, default=0) < 0.05:
        raise ValueError(f"the marks of the experts fit nowhere clearly (best place: {fits[best]:.0%} the same)")
    return best


class Source:
    name = title = root = licence = link = ""
    connections = 1  # to the server, for each recording

    def __init__(self, root: str | None = None):
        self.root = root or self.root

    def items(self) -> list[str]:
        raise NotImplementedError

    def read(self, item: str) -> list[Recording]:
        raise NotImplementedError


class Challenge(Source):
    """Massachusetts General Hospital: nights of people examined for sleep disorders. 994 with sleep stages, 989
    without.
    """

    name, title = "challenge", "PhysioNet/CinC Challenge 2018 (Boston, USA)"
    root = f"{PHYSIONET}/challenge-2018/1.0.0"
    licence, link = "ODC-BY 1.0", "https://physionet.org/content/challenge-2018/1.0.0/"
    wanted = {
        "F3": "F3-M2",
        "F4": "F4-M1",
        "C3": "C3-M2",
        "C4": "C4-M1",
        "O1": "O1-M2",
        "O2": "O2-M1",
        "E1": "E1-M2",
        "chin": "Chin1-Chin2",
    }

    def items(self) -> list[str]:
        return [
            f"{part}/{r.strip('/').split('/')[0]}"
            for part in ("training", "test")
            for r in fetch(f"{self.root}/{part}/RECORDS").decode().split()
        ]

    @staticmethod
    def notes(raw: bytes) -> list[tuple[int, str]]:
        """WFDB annotation file -> (sample, text)."""
        out, at, i = [], 0, 0
        while i + 1 < len(raw):
            word = raw[i] | raw[i + 1] << 8
            kind, step, i = word >> 10, word & 1023, i + 2
            if word == 0:
                break
            if kind == 59:  # a jump: a signed 32-bit number, high half first
                at += int.from_bytes(raw[i + 2 : i + 4] + raw[i : i + 2], "little", signed=True)
                i += 4
            elif kind == 63:  # text for the annotation before it
                if out:
                    out[-1] = (out[-1][0], raw[i : i + step].split(b"\0")[0].decode("latin-1"))
                i += step + step % 2
            elif kind not in (60, 61, 62):
                at += step
                out.append((at, ""))
        return out

    def read(self, item: str) -> list[Recording]:
        part, name = item.split("/")
        where = f"{self.root}/{part}/{name}/{name}"
        head = fetch(where + ".hea").decode().splitlines()
        count, rate, n = (int(float(v)) for v in head[0].split()[1:4])
        rows = [h.split() for h in head[1 : 1 + count]]
        order = [next(i for i, r in enumerate(rows) if r[-1] == w) for w in self.wanted.values()]
        gain = np.array([float(rows[i][2].split("/")[0].split("(")[0]) for i in order], np.float32)
        raw = np.frombuffer(fetch(where + ".mat", 24, 2 * count * n), "<i2").reshape(n, count)
        x = np.stack([pack(to_100hz(raw[:, i] / g, rate)) for i, g in zip(order, gain)])
        y = np.full(n // rate // 30, -1, np.int8)
        if part == "training":
            code = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
            at = [(t / rate, code[s]) for t, s in self.notes(fetch(where + ".arousal")) if s in code]
            y = _epochs(n / rate, [(t, end, s) for (t, s), (end, _) in zip(at, at[1:] + [(n / rate, 0)])])
        return [Recording(name, name, tuple(self.wanted), x, y)]


class Haaglanden(Source):
    """Haaglanden Medisch Centrum: 151 people examined for sleep disorders."""

    name, title = "hmc", "HMC Sleep Staging Database (The Hague, Netherlands)"
    root = f"{PHYSIONET}/hmc-sleep-staging/1.1"
    licence, link = "CC BY 4.0", "https://physionet.org/content/hmc-sleep-staging/1.1/"
    wanted = {
        "F4": "EEG F4-M1",
        "C3": "EEG C3-M2",
        "C4": "EEG C4-M1",
        "O2": "EEG O2-M1",
        "E1": "EOG E1-M2",
        "chin": "EMG chin",
    }

    def items(self) -> list[str]:
        return [r.split("/")[-1][:-4] for r in fetch(f"{self.root}/RECORDS").decode().split()]

    def read(self, item: str) -> list[Recording]:
        e = Edf(fetch(f"{self.root}/recordings/{item}.edf"))
        x = np.stack([pack(to_100hz(e.signal(w), e.rate(w))) for w in self.wanted.values()])
        code, spans = {f"Sleep stage {s}": i for i, s in enumerate(STAGES)}, []
        for row in csv.reader(
            io.StringIO(fetch(f"{self.root}/recordings/{item}_sleepscoring.txt").decode("utf-8-sig")),
            skipinitialspace=True,
        ):
            if len(row) > 4 and row[4].strip() in code:
                spans.append((float(row[2]), float(row[2]) + float(row[3]), code[row[4].strip()]))
        return [Recording(item, item, tuple(self.wanted), x, _epochs(x.shape[1] / RATE, spans))]


class Bitbrain(Source):
    """Bitbrain: 128 nights of 100 volunteers, recorded in the laboratory way and with a headband at the same time."""

    name, title = "boas", "BOAS (Zaragoza, Spain)"
    root = "https://s3.amazonaws.com/openneuro.org/ds005555"
    licence, link = "CC0", "https://openneuro.org/datasets/ds005555"
    lab = {
        "F3": "PSG_F3",
        "F4": "PSG_F4",
        "C3": "PSG_C3",
        "C4": "PSG_C4",
        "O1": "PSG_O1",
        "O2": "PSG_O2",
        "chin": "PSG_EMG",
    }
    band = {"AF7": "HB_1", "AF8": "HB_2"}

    @cached_property
    def people(self) -> dict[str, str]:
        return {r["participant_id"]: r["pid"] for r in _table(fetch(f"{self.root}/participants.tsv"), "\t")}

    def items(self) -> list[str]:
        return list(self.people)

    def read(self, item: str) -> list[Recording]:
        where, out = f"{self.root}/{item}/eeg/{item}_task-Sleep_acq-", []
        rows = _table(fetch(where + "psg_events.tsv"), "\t")
        for kind, wanted in (("psg", self.lab), ("headband", self.band)):
            e = Edf(fetch(f"{where}{kind}_eeg.edf"))
            x = np.stack([pack(to_100hz(e.signal(w), e.rate(w))) for w in wanted.values()])
            spans = [
                (float(r["onset"]), float(r["onset"]) + float(r["duration"]), int(float(r["stage_hum"])))
                for r in rows
                if r["stage_hum"] in ("0", "1", "2", "3", "4")
            ]
            out.append(
                Recording(
                    f"{item}_{kind}", f"p{self.people[item]}", tuple(wanted), x, _epochs(x.shape[1] / RATE, spans)
                )
            )
        return out


class Dreem(Source):
    """Dreem Open Datasets: 25 healthy sleepers and 55 people with sleep apnea. Five experts scored every night.

    The experts scored whole recordings, but most files hold only the part from lights off to lights on, and do not say
    where it starts. Each file has a list of stages of its own, though, which is close to the majority of the five.
    ``first_mark`` finds the start with it.
    """

    name, title = "dod", "Dreem Open Datasets (France and USA)"
    root = f"{ZENODO}/15900394/files"
    marks = (
        "https://codeload.github.com/Dreem-Organization/dreem-learning-evaluation/tar.gz/"
        "1e4c142d84634b60898845243b01b81d7eb4acec"
    )
    licence, link, connections = "MIT", "https://zenodo.org/records/15900394", 12
    # what each electrode against the ear is made of, in the order of preference: (first channel, sign, second channel)
    made_of = {
        "F3": (("F3_M2",),),
        "F4": (("F4_M1",), ("F4_O2", 1, "O2_M1")),
        "C3": (("C3_M2",),),
        "C4": (("C4_M1",),),
        "O1": (("O1_M2",), ("F3_M2", -1, "F3_O1")),
        "O2": (("O2_M1",), ("F4_M1", -1, "F4_O2")),
    }

    def _url(self, part: str) -> str:
        return f"{self.root}/{part}.zip/content" if "://" in self.root else f"{self.root}/{part}.zip"

    @cached_property
    def _members(self) -> dict:
        return {part: members(self._url(part)) for part in ("dodh", "dodo")}

    @cached_property
    def _experts(self) -> dict[str, list]:
        """dodh/<name> -> the marks of the five experts"""
        raw, out = fetch(self.marks if "://" in self.root else f"{self.root}/marks.tar.gz"), {}
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            for f in sorted(tar.getmembers(), key=lambda f: f.name):
                p = f.name.split("/")
                if f.isfile() and "scorers" in p and p[-1].endswith(".json"):
                    out.setdefault(f"{p[-3]}/{p[-1][:-5]}", []).append(json.loads(tar.extractfile(f).read()))
        return out

    def labels(self, item: str, own: np.ndarray) -> np.ndarray:
        """(experts, epochs of the file); ``own``: the list of stages in the file"""
        rows = self._experts[item]
        marks = np.full((len(rows), max(len(own), *map(len, rows))), -1, np.int8)
        for row, m in zip(marks, rows):
            row[: len(m)] = [v if v in (0, 1, 2, 3, 4) else -1 for v in m]
        first = first_mark(own, marks)
        return marks[:, first : first + len(own)]

    def items(self) -> list[str]:
        there = (n[:-3] for m in self._members.values() for n in m if n.endswith(".h5"))
        return sorted(n for n in there if n in self._experts)  # one more recording has no marks from the experts

    def read(self, item: str) -> list[Recording]:
        import h5py

        part, name = item.split("/")
        with h5py.File(io.BytesIO(member(self._url(part), self._members[part][item + ".h5"], self.connections))) as f:
            there = {f"{k}": g for g in ("eeg", "emg") for k in f["signals"][g]}
            get = lambda k: to_100hz(
                f["signals"][there[k]][k][:], 250
            )  # (the numbers are microvolts, although the file says mV)
            x = {}
            for place, ways in self.made_of.items():
                way = next((w for w in ways if set(w[::2]) <= set(there)), None)
                if way:
                    x[place] = get(way[0]) if len(way) == 1 else get(way[0]) + way[1] * get(way[2])
            x["chin"] = get("EMG")
            y = self.labels(item, f["hypnogram"][:])[:, : len(x["chin"]) // (30 * RATE)]
        signals = pack(np.stack(list(x.values()))[:, : y.shape[1] * 30 * RATE])
        return [Recording(f"{part}_{name}", name, tuple(x), signals, y)]


class SleepEdf(Source):
    """The best known open set: 153 nights of 78 healthy people from 1987 to 1991, recorded on tape between two head
    electrodes.
    """

    name, title = "sleepedf", "Sleep-EDF Expanded, cassette part (Leiden, Netherlands)"
    root = f"{PHYSIONET}/sleep-edfx/1.0.0"
    licence, link = "ODC-BY 1.0", "https://physionet.org/content/sleep-edfx/1.0.0/"
    wanted = {"Fpz": "EEG Fpz-Cz", "Oz": "EEG Pz-Oz"}

    @cached_property
    def _files(self) -> list[str]:
        rows = [r.split() for r in fetch(f"{self.root}/SHA256SUMS.txt").decode().splitlines()]
        return sorted(
            r[1].split("/")[-1]
            for r in rows
            if len(r) == 2 and r[1].startswith("sleep-cassette/") and r[1].endswith(".edf")
        )

    def items(self) -> list[str]:
        return [f[:-8] for f in self._files if f.endswith("-PSG.edf")]

    def read(self, item: str) -> list[Recording]:
        e = Edf(fetch(f"{self.root}/sleep-cassette/{item}-PSG.edf"))
        marks = Edf(
            fetch(
                f"{self.root}/sleep-cassette/"
                + next(f for f in self._files if f.startswith(item[:6]) and "Hypnogram" in f)
            )
        ).notes()
        code = {
            "Sleep stage W": 0,
            "Sleep stage 1": 1,
            "Sleep stage 2": 2,
            "Sleep stage 3": 3,
            "Sleep stage 4": 3,
            "Sleep stage R": 4,
        }
        x = np.stack([pack(to_100hz(e.signal(w), e.rate(w))) for w in self.wanted.values()])
        y = _epochs(x.shape[1] / RATE, [(t, t + long, code[s]) for t, long, s in marks if s in code])
        # these tapes run for 20 hours: the night plus half an hour on each side is kept, as is usual
        asleep = np.flatnonzero(y > 0)
        a, b = max(0, asleep[0] - 60), min(len(y), asleep[-1] + 61)
        return [Recording(item, item[:5], tuple(self.wanted), x[:, a * 30 * RATE : b * 30 * RATE], y[a:b])]


class Headband(Source):
    """prefSLEEP-8: eight nights at home with a headband; two experts marked every sleep spindle in ten pieces of three
    minutes.
    """

    name, title = "prefsleep", "prefSLEEP-8 (home recordings)"
    root = f"{ZENODO}/22975566/files/prefSLEEP-8_v1_3.zip/content"
    licence, link = "CC BY 4.0", "https://zenodo.org/records/22975566"

    @cached_property
    def _members(self) -> dict:
        return members(self.root)

    def _get(self, name: str) -> bytes:
        return member(self.root, self._members[name], 4)

    def items(self) -> list[str]:
        return sorted(n[4:-4] for n in self._members if n.startswith("eeg/") and n.endswith(".edf"))

    def read(self, item: str) -> list[Recording]:
        e, rate = Edf(self._get(f"eeg/{item}.edf")), 256
        scored = next(
            r["scored_channel_label"] for r in _table(self._get("metadata/recordings.csv")) if r["recording_id"] == item
        )
        code = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}
        spans = [
            (30.0 * (int(r["epoch"]) - 1), 30.0 * int(r["epoch"]), code[r["sleep_stage"]])
            for r in _table(self._get(f"annotations/sleep_stages/{item}_sleep_stages.csv"))
            if r["sleep_stage"] in code
        ]
        x = pack(to_100hz(e.signal(scored), e.rate(scored)))[None]  # only the channel that the experts looked at
        seconds = lambda rows: np.array(
            [[(int(r["start_sample"]) - 1) / rate, int(r["end_sample"]) / rate] for r in rows], np.float64
        ).reshape(-1, 2)
        spindles = {
            f"spindles_{who}": seconds(_table(self._get(f"annotations/spindles/events/{item}_spindles_{who}.csv")))
            for who in ("at", "js")
        }
        return [
            Recording(
                item,
                item,
                ("AF7",),
                x,
                _epochs(x.shape[1] / RATE, spans),
                {
                    "pieces": seconds(_table(self._get(f"annotations/spindles/n2_segments/{item}_n2_segments.csv"))),
                    **spindles,
                },
            )
        ]


class Newborn(Source):
    """Cork University Maternity Hospital: 169 hours of 53 newborns after a lack of oxygen, graded from 1 (normal or
    mild) to 4 (inactive).
    """

    name, title = "newborn", "Neonatal EEG graded for background abnormalities (Cork, Ireland)"
    root = f"{ZENODO}/7477575/files"
    licence, link = "CC BY 4.0", "https://zenodo.org/records/7477575"
    channels = ("F3", "F4", "C3", "C4", "O1", "O2", "T3", "T4", "Cz")

    def _url(self, name: str) -> str:
        return f"{self.root}/{name}/content" if "://" in self.root else f"{self.root}/{name}"

    @cached_property
    def _members(self) -> dict:
        return {n.split("/")[-1][:-4]: i for n, i in members(self._url("EDF_format.zip")).items() if n.endswith(".edf")}

    @cached_property
    def _grades(self) -> dict[str, dict]:
        return {r["file_ID"]: r for r in _table(fetch(self._url("eeg_grades.csv")))}

    def items(self) -> list[str]:
        return [i for i in self._grades if i in self._members]

    def read(self, item: str) -> list[Recording]:
        e, row = Edf(member(self._url("EDF_format.zip"), self._members[item], 4)), self._grades[item]
        x = np.stack([pack(to_100hz(e.signal(c), e.rate(c))) for c in self.channels])
        return [Recording(item, row["baby_ID"], self.channels, x, np.array([int(row["grade"]) - 1], np.int8))]


class Arithmetic(Source):
    """EEGMAT: 36 people at rest and while they subtract numbers in their head.

    One of the tests in the BrainCodes paper.
    """

    name, title = "eegmat", "EEG During Mental Arithmetic Tasks (Kyiv, Ukraine)"
    root = f"{PHYSIONET}/eegmat/1.0.0"
    licence, link = "ODC-BY 1.0", "https://physionet.org/content/eegmat/1.0.0/"
    channels = tuple("Fp1 Fp2 F3 F4 F7 F8 T3 T4 C3 C4 T5 T6 P3 P4 O1 O2 Fz Cz Pz".split())

    def items(self) -> list[str]:
        if "://" not in self.root:
            return sorted(p.stem for p in Path(self.root).glob("Subject*.edf"))
        return [f"Subject{i:02d}_{k}" for i in range(36) for k in (1, 2)]

    def read(self, item: str) -> list[Recording]:
        e = Edf(fetch(f"{self.root}/{item}.edf"))
        x = np.stack([pack(to_100hz(e.signal(f"EEG {c}"), e.rate(f"EEG {c}"))) for c in self.channels])
        return [Recording(item, item[:9], self.channels, x, np.array([int(item[-1]) - 1], np.int8))]


SOURCES = {c.name: c for c in (Challenge, Haaglanden, Bitbrain, Dreem, SleepEdf, Headband, Newborn, Arithmetic)}
