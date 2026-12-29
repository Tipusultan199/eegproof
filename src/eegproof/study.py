"""The study, step by step.

Every step writes files and is skipped when they are there, so a stopped run goes on where it was.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass
from functools import cached_property, partial
from pathlib import Path

import numpy as np
import torch

from . import braincodes, card, prepare, probe, sheet, tamper, training
from . import reader as R
from .checker import Card
from .config import Config
from .machine import cpus, pool
from .signals import Recording, recorded
from .sources import STAGES
from .stats import scores, table
from .training import Judge, say

HEAD = ("F3", "F4", "C3", "C4", "O1", "O2")


@dataclass(frozen=True)
class Kind:
    """A points card for recordings that have these places on the head.

    Without ``absolute`` it may not use microvolts.
    """

    places: tuple[str, ...]
    absolute: bool = True
    learned_from: str = "sheets"  # "pairs": the same nights as if recorded between two electrodes on the head

    def lines(self) -> list[sheet.Value]:
        """The chin only counts relative to its calmest level, because its loudness depends on how the electrodes are
        glued on.
        """
        return [v for v in sheet.lines(self.places, absolute=self.absolute) if v.place != "chin" or v.scale != 1]


KINDS = {
    "full": Kind(("front", "middle", "back", "eye", "chin")),
    "no eye": Kind(("front", "middle", "back", "chin")),
    "front": Kind(("front",)),
    "pairs": Kind(("front", "back"), False, "pairs"),
    "front pair": Kind(("front",), False, "pairs"),
    "full, no microvolts": Kind(("front", "middle", "back", "eye", "chin"), False),
    "no eye, no microvolts": Kind(("front", "middle", "back", "chin"), False),
    "front, no microvolts": Kind(("front",), False),
    "head only": Kind(("front", "middle", "back")),
}


@dataclass(frozen=True)
class Test:
    title: str
    source: str
    part: str  # which recordings of the source: a piece of their names
    card: str  # which points card fits the electrodes; decided from the file headers alone


TESTS = {
    "boston": Test("Boston, new people", "challenge", "", "full"),
    "hague": Test("The Hague", "hmc", "", "full"),
    "zaragoza": Test("Zaragoza, laboratory", "boas", "_psg", "no eye"),
    "headband": Test("Zaragoza, headband", "boas", "_headband", "front"),
    "healthy": Test("Dreem, healthy sleepers", "dod", "dodh_", "no eye"),
    "apnea": Test("Dreem, sleep apnea", "dod", "dodo_", "no eye"),
    "leiden": Test("Leiden (Sleep-EDF)", "sleepedf", "", "pairs"),
    "home": Test("At home (prefSLEEP-8)", "prefsleep", "", "front pair"),
}


def seed_of(*words: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(" ".join(words).encode()))


def save_judge(j: Judge, file: Path) -> None:
    torch.save(
        dict(
            size=asdict(j.reader.size),
            weights={
                k: v.half() if v.is_floating_point() and not k.endswith(("middle", "spread")) else v
                for k, v in j.state_dict().items()
            },
        ),
        file,
    )


def load_judge(file: Path, device: str = "cpu") -> Judge:
    d = torch.load(file, map_location="cpu", weights_only=True)
    j = Judge(R.Reader(R.Size(**d["size"])))
    j.load_state_dict({k: v.float() for k, v in d["weights"].items()})
    return j.to(device).eval()


class Study:
    def __init__(self, cfg: Config, data: Path, out: Path, device: str):
        self.cfg, self.data, self.out, self.device = cfg, data, out, device
        self.raw, self.models = out / "raw", out / "raw" / "models"
        for f in (self.models, out / "cards"):
            f.mkdir(parents=True, exist_ok=True)
        self.split = prepare.split(data, cfg.test, cfg.check)

    # ---- small helpers ----
    @cached_property
    def tests(self) -> dict[str, list[str]]:
        """Names of the recordings of every test. Sources that could not be fetched are left out."""
        out = {
            k: self.split["test"] if k == "boston" else [n for n in prepare.names(self.data, t.source) if t.part in n]
            for k, t in TESTS.items()
            if t.source in self.cfg.sources
        }
        return {k: v for k, v in out.items() if v}

    def file(self, source: str, name: str, kind: str = "signals") -> Path:
        return self.data / source / kind / f"{name}.npz"

    def files(self, names: list[str]) -> list[Path]:
        return [self.file("challenge", n) for n in names]

    @cached_property
    def labels(self) -> dict[str, np.ndarray]:
        """Sleep stages of the nights from Boston that are for learning and for choosing settings."""
        return {n: np.load(self.file("challenge", n, "sheets"))["y"] for n in self.split["train"] + self.split["check"]}

    def note(self, name: str, value) -> None:
        (self.out / name).parent.mkdir(parents=True, exist_ok=True)
        (self.out / name).write_text(json.dumps(value, indent=1), encoding="utf-8")

    # ---- the reader ----
    def pretrain(self) -> R.Reader:
        c = self.cfg
        m = training.pretrain(
            self.files(self.split["train"] + self.split["unlabelled"]),
            self.files(self.split["check"][:30]),
            self.models,
            R.Size(**c.size),
            self.device,
            c.pretrain_minutes,
            c.pretrain_steps,
            c.pretrain_batch,
            gigabytes=c.gigabytes,
        )
        (self.out / "logs").mkdir(exist_ok=True)
        (self.out / "logs" / "pretraining.json").write_text((self.models / "reader.json").read_text())
        return m

    @cached_property
    def _few(self) -> list[Recording]:
        return [Recording.load(f) for f in self.files(self.split["check"][:40])]

    def _kappa(self, answer) -> float:
        """Agreement with the experts on validation nights."""
        return float(scores(sum(table(r.y, answer(r).argmax(1)) for r in self._few))[1])

    def _teach(
        self, base: R.Reader, names: list[str], steps: int, minutes: float, seed: int, check=None
    ) -> tuple[Judge, dict]:
        c = self.cfg
        return training.teach_reader(
            base,
            self.files(names),
            [self.labels[n] for n in names],
            self.device,
            steps,
            minutes,
            check,
            c.teach_batch,
            c.gigabytes,
            seed,
        )

    def teach(self) -> None:
        base = R.load(self.models / "reader.pt", self.device)
        for seed in range(self.cfg.seeds):
            if not (self.models / f"judge_{seed}.pt").exists():
                say(
                    f"the reader learns sleep stages from {len(self.split['train'])} nights ({seed + 1} of"
                    f" {self.cfg.seeds})"
                )
                j, log = self._teach(
                    base,
                    self.split["train"],
                    self.cfg.teach_steps,
                    self.cfg.teach_minutes,
                    seed,
                    lambda m: self._kappa(lambda r: m.answers(r, r.channels, self.device)),
                )
                save_judge(j, self.models / f"judge_{seed}.pt")
                self.note(f"logs/reader_{seed}.json", log)
        self._freeze("reader", lambda r: training.averages(base, r, r.channels, self.device))
        self._probe("reader")

    # ---- frozen models with a small readout ----
    def frozen(self, which: str, name: str) -> Path:
        return self.raw / "frozen" / which / f"{name}.npy"

    def _freeze(self, which: str, describe) -> None:
        """Describes every night for learning and for settings once, with the model as it is."""
        todo = [n for n in self.split["train"] + self.split["check"] if not self.frozen(which, n).exists()]
        self.frozen(which, "x").parent.mkdir(parents=True, exist_ok=True)
        for r in prepare.ahead(self.files(todo), Recording.load):
            np.save(self.frozen(which, r.name), describe(r).flatten(1).cpu().numpy().astype(np.float16))

    def _probe(self, which: str) -> None:
        file = self.models / f"probe_{which}.pt"
        if file.exists():
            return
        (h, y), (hc, yc) = (
            ([np.load(self.frozen(which, n)) for n in part], [self.labels[n] for n in part])
            for part in (self.split["train"], self.split["check"])
        )
        m, setting = probe.best(h, y, hc, yc, 5, self.device, steps=self.cfg.probe_steps)
        say(f"{which}, frozen, with a small readout: kappa on validation nights {setting['validation_kappa']:.3f}")
        torch.save(dict(weights=m.state_dict(), inputs=h[0].shape[1], hidden=setting["hidden"]), file)
        self.note(f"logs/probe_{which}.json", setting)

    def _load_probe(self, which: str) -> probe.Probe:
        d = torch.load(self.models / f"probe_{which}.pt", map_location="cpu", weights_only=True)
        m = probe.Probe(d["inputs"], 5, d["hidden"])
        m.load_state_dict(d["weights"])
        return m.to(self.device).eval()

    # ---- BrainCodes ----
    @cached_property
    def bc(self) -> braincodes.BrainCodes | None:
        return braincodes.BrainCodes(self.data / "braincodes", self.device) if self.cfg.braincodes_seeds else None

    def _codes(self, r: Recording, channels: tuple[str, ...] = HEAD) -> np.ndarray:
        return self.bc.codes(torch.from_numpy(r.volts(channels)).to(self.device), channels).cpu().numpy()

    def braincodes(self) -> None:
        c, train, few = self.cfg, self.split["train"], self.split["check"]
        if (
            all(
                (self.models / f"{n}.pt").exists()
                for n in (*(f"braincodes_{s}" for s in range(c.braincodes_seeds)), "probe_braincodes")
            )
            or not self.bc
        ):
            return
        say(f"BrainCodes turns {len(train) + len(few)} nights into codes")
        codes = {}
        for r in prepare.ahead(self.files(train + few), Recording.load):
            codes[r.name] = self._codes(r)
            if len(codes) % 200 == 0:
                say(f"{len(codes)} nights")
        plain = braincodes.Tuned(self.bc, HEAD).to(self.device).eval()

        @torch.no_grad()
        def describe(r: Recording) -> torch.Tensor:
            return torch.cat(
                [
                    plain.averages(p.to(self.device), HEAD)
                    for p in torch.from_numpy(codes[r.name]).split(braincodes.MOST)
                ]
            )

        self._freeze("braincodes", describe)
        self._probe("braincodes")
        for seed in range(c.braincodes_seeds):
            file = self.models / f"braincodes_{seed}.pt"
            if file.exists():
                continue
            say(f"BrainCodes learns sleep stages from {len(train)} nights ({seed + 1} of {c.braincodes_seeds})")
            m, log = braincodes.tune(
                self.bc,
                [codes[n] for n in train],
                [self.labels[n] for n in train],
                HEAD,
                c.braincodes_steps,
                c.braincodes_minutes,
                lambda m: self._kappa(lambda r: m.answers(codes[r.name], HEAD)),
                seed=seed,
            )
            torch.save({k: v for k, v in m.state_dict().items() if ".tokenizer." not in k}, file)
            self.note(f"logs/braincodes_{seed}.json", log)

    def _load_tuned(self, seed: int) -> braincodes.Tuned:
        m = braincodes.Tuned(self.bc, HEAD)
        m.load_state_dict(
            torch.load(self.models / f"braincodes_{seed}.pt", map_location="cpu", weights_only=True), strict=False
        )
        return m.to(self.device).eval()

    # ---- points cards ----
    def _shares(self, j: Judge, names: list[str], place: Path) -> list[np.ndarray]:
        """What a trained reader thinks of nights without labels: the chance of every stage in every epoch."""
        place.mkdir(parents=True, exist_ok=True)
        todo = [n for n in names if not (place / f"{n}.npy").exists()]
        for r in prepare.ahead(self.files(todo), Recording.load):
            np.save(place / f"{r.name}.npy", np.exp(j.answers(r, r.channels, self.device)).astype(np.float32))
        return [np.load(place / f"{n}.npy") for n in names]

    def cards(self) -> None:
        """Every card is learned from the experts' labels and, as an alternative, from the reader's opinion on all
        nights; validation nights decide.
        """
        todo = [k for k in KINDS if not (self.out / "cards" / f"{k}.json").exists()]
        if not todo:
            return
        train, few, more = self.split["train"], self.split["check"], self.split["unlabelled"]
        say(f"the reader gives its opinion on {len(train) + len(more)} nights")
        shares = self._shares(load_judge(self.models / "judge_0.pt", self.device), train + more, self.raw / "shares")
        choices = (
            json.loads((self.out / "cards" / "choices.json").read_text())
            if (self.out / "cards" / "choices.json").exists()
            else {}
        )
        stored: dict[str, tuple] = {}
        for key in todo:
            kind = KINDS[key]
            if kind.learned_from not in stored:
                stored = {
                    kind.learned_from: tuple(
                        prepare.sheets(self.data, "challenge", part, kind.learned_from)[0]
                        for part in (train, more, few)
                    )
                }
            lines, tried = kind.lines(), []
            A, B, C = ([sheet.values(s, lines) for s in part] for part in stored[kind.learned_from])
            for teacher, tables, labels in (("experts", A, [self.labels[n] for n in train]), ("reader", A + B, shares)):
                fit = partial(
                    card.fit, answers=STAGES, keep=self.cfg.keep, steps_=self.cfg.card_steps, device=self.device
                )
                first = fit(tables, labels, lines, smooth=0.1)
                at = [lines.index(v) for v in first.lines]
                tables, checks = [t[:, at] for t in tables], [t[:, at] for t in C]
                for smooth in self.cfg.smooth:
                    c = first if smooth == 0.1 else fit(tables, labels, first.lines, smooth=smooth)
                    k = float(scores(sum(table(self.labels[n], c.totals(v).argmax(1)) for n, v in zip(few, checks)))[1])
                    tried.append((k, dict(teacher=teacher, smooth=smooth, validation_kappa=round(k, 4)), c))
            k, choice, c = max(tried, key=lambda t: t[0])
            at, nights = [lines.index(v) for v in c.lines], lambda part, places: np.stack(
                [sheet.nightly(s, places) for s in part]  # noqa: B023
            )
            wanted, (train_, more_, few_) = card.night_values(c.lines), stored[kind.learned_from]
            c.known = card.know(
                [t[:, at] for t in A + B],
                nights(train_ + more_, wanted),
                c.lines,
                [t[:, at] for t in C],
                nights(few_, wanted),
            )
            c.save(self.out / "cards" / f"{key}.json")
            choices[key] = dict(choice, name=c.name(), lines=len(c.lines), tried=[t[1] for t in tried])
            self.note("cards/choices.json", choices)
            say(
                f"card '{key}': learned from the {choice['teacher']}, smooth {choice['smooth']}, kappa on validation"
                f" nights {k:.3f}"
            )

    def card(self, key: str) -> Card:
        return Card.load(self.out / "cards" / f"{key}.json")

    # ---- all systems on all tests ----
    def answers_file(self, system: str, test: str) -> Path:
        f = self.raw / "answers" / system / f"{test}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        return f

    def _at_home(self, c: Card, test: str, v: list[np.ndarray], u: list[np.ndarray]) -> list[np.ndarray]:
        """Which epochs would be of a kind that the card knows, if it had also seen the other half of this laboratory's
        recordings, without labels?
        """
        names, source = self.tests[test], TESTS[test].source
        people = prepare.sheets(self.data, source, names)[2]
        who = sorted(set(people))
        half = dict(zip(who, seed_of("half", test).permutation(len(who)) % 2))
        out = [c.known(a, b) for a, b in zip(v, u)]
        for h in (0, 1):
            other = [i for i, p in enumerate(people) if half[p] != h]
            if other:
                wider = card.meet(c.known, [v[i] for i in other], np.stack([u[i] for i in other]))
                for i, p in enumerate(people):
                    if half[p] == h:
                        out[i] = wider(v[i], u[i])
        return out

    def _card_answers(self, helpers) -> None:
        for test, names in self.tests.items():
            t = TESTS[test]
            systems = {"card": t.card}
            if t.card in ("full", "no eye", "front"):
                systems["card, no microvolts"] = f"{t.card}, no microvolts"
            if t.card in ("full", "no eye"):
                systems["card, head only"] = "head only"
            for system, key in systems.items():
                file = self.answers_file(system, test)
                if not file.exists():
                    points, lead, v, u = zip(
                        *helpers.map(
                            prepare.use_card,
                            [str(self.out / "cards" / f"{key}.json")] * len(names),
                            [str(self.file(t.source, n, "sheets")) for n in names],
                            chunksize=4,
                        )
                    )
                    c = self.card(key)
                    rows = dict(
                        points=points,
                        lead=lead,
                        known=[c.known(a, b) for a, b in zip(v, u)],
                        night=[np.array(c.known.whole(b)) for b in u],
                        known_at_home=self._at_home(c, test, v, u),
                    )
                    np.savez(file, **{f"{n}/{k}": a for k, part in rows.items() for n, a in zip(names, part)})

    def _systems(self, test: str) -> list[str]:
        """The black boxes that can read the electrodes of this test."""
        c, whole = self.cfg, TESTS[test].card in ("full", "no eye")
        out = [f"reader {s}" for s in range(c.seeds)]
        if whole:
            out += (
                [f"reader, head only {s}" for s in range(c.seeds)]
                + ["reader, frozen"]
                + ["BrainCodes, frozen"] * bool(c.braincodes_seeds)
            )
        if whole or test == "headband":
            out += [f"BrainCodes {s}" for s in range(c.braincodes_seeds)]
        return out

    @cached_property
    def _nets(self) -> dict:
        nets: dict = {
            f"reader {s}": load_judge(self.models / f"judge_{s}.pt", self.device) for s in range(self.cfg.seeds)
        }
        nets |= {
            "base": R.load(self.models / "reader.pt", self.device).eval(),
            "reader, frozen": self._load_probe("reader"),
        }
        if self.bc:
            nets |= {f"BrainCodes {s}": self._load_tuned(s) for s in range(self.cfg.braincodes_seeds)} | {
                "BrainCodes, frozen": self._load_probe("braincodes"),
                "BrainCodes frozen body": braincodes.Tuned(self.bc, HEAD).to(self.device).eval(),
            }
        return nets

    def black_boxes(self, r: Recording, systems: list[str]) -> dict[str, np.ndarray]:
        """(epochs, stages) logarithms of the chances from each system, for one recording."""
        channels = recorded(r)  # an electrode that recorded nothing is left out, as the ruler does
        nets, head = self._nets, tuple(c for c in channels if c in braincodes.AREA) or tuple(
            c for c in r.channels if c in braincodes.AREA
        )
        codes = self._codes(r, head) if any(s.startswith("BrainCodes") for s in systems) else None
        out = {}
        for s in systems:
            if s == "reader, frozen":
                out[s] = probe.read(
                    nets[s],
                    training.averages(nets["base"], r, channels, self.device).flatten(1).cpu().numpy(),
                    self.device,
                )
            elif s == "BrainCodes, frozen":
                h = [
                    nets["BrainCodes frozen body"].averages(p.to(self.device), head)
                    for p in torch.from_numpy(codes).split(braincodes.MOST)
                ]
                out[s] = probe.read(nets[s], torch.cat(h).flatten(1).cpu().numpy(), self.device)
            elif s.startswith("BrainCodes"):
                out[s] = nets[s].answers(codes, head)
            elif "head only" in s:
                out[s] = nets[s.replace(", head only", "")].answers(r, head, self.device)
            else:
                out[s] = nets[s].answers(r, channels, self.device)
        return {k: v.astype(np.float16) for k, v in out.items()}

    @torch.no_grad()
    def answers(self) -> None:
        with pool(cpus()) as helpers:
            self._card_answers(helpers)
        for test, names in self.tests.items():
            systems = [s for s in self._systems(test) if not self.answers_file(s, test).exists()]
            if not systems:
                continue
            say(f"{TESTS[test].title}: {len(names)} recordings, {len(systems)} systems")
            got: dict[str, dict] = {s: {} for s in systems}
            for r in prepare.ahead([self.file(TESTS[test].source, n) for n in names], Recording.load):
                for s, v in self.black_boxes(r, systems).items():
                    got[s][r.name] = v
            for s, v in got.items():
                np.savez(self.answers_file(s, test), **v)

    # ---- attacks ----
    def _some(self, test: str, n: int) -> list[str]:
        names = self.tests[test]
        return sorted(seed_of("attack", test).permutation(names)[:n].tolist())

    def _open(self, file: Path) -> tuple[list[dict], list[str]]:
        """What an attack has found so far, and the tests that are still open: recordings from a slow server can arrive
        after the first run.
        """
        found = json.loads(file.read_text()) if file.exists() else []
        return found, [t for t in self.tests if t not in {d["test"] for d in found}]

    def attacks(self) -> None:
        with pool(cpus()) as helpers:
            file = self.raw / "within.json"
            found, tests = self._open(file)
            if tests:
                say("attacks within the limits of the guarantee")
                jobs = [(t, n) for t in tests for n in self._some(t, self.cfg.attacked)]
                done = helpers.map(
                    tamper.within,
                    [str(self.out / "cards" / f"{TESTS[t].card}.json") for t, _ in jobs],
                    [str(self.file(TESTS[t].source, n, "sheets")) for t, n in jobs],
                )
                file.write_text(json.dumps(found + [dict(test=t, name=n, **d) for (t, n), d in zip(jobs, done)]))
            file = self.raw / "forged.json"
            found, tests = self._open(file)
            if tests:
                say("forged sheets")
                jobs = [
                    (t, n, o)
                    for t in tests
                    for names in [self._some(t, self.cfg.attacked)]
                    for n, o in zip(names, names[1:] + names[:1])
                ]
                done = helpers.map(
                    tamper.forged,
                    [str(self.out / "cards" / f"{TESTS[t].card}.json") for t, _, _ in jobs],
                    *([str(self.file(TESTS[j[0]].source, j[i])) for j in jobs] for i in (1, 2)),
                )
                file.write_text(json.dumps(found + [dict(test=t, name=n, **d) for (t, n, _), d in zip(jobs, done)]))
            self._disturb(helpers)

    @torch.no_grad()
    def _disturb(self, helpers) -> None:
        """The same disturbed recordings for the card and for the black boxes."""
        for test in ("boston", "hague"):
            file = self.raw / f"disturbed_{test}.npz"
            if file.exists() or test not in self.tests:
                continue
            names = self._some(test, self.cfg.disturbed)
            say(f"{TESTS[test].title}: {len(names)} recordings with {len(tamper.DISTURBANCES)} disturbances")
            jobs = [(n, how) for n in names for how in ("none", *tamper.DISTURBANCES)]
            key = str(self.out / "cards" / f"{TESTS[test].card}.json")
            cards = helpers.map(
                tamper.disturbed,
                [key] * len(jobs),
                [str(self.file(TESTS[test].source, n)) for n, _ in jobs],
                [h for _, h in jobs],
            )
            systems, keep = ["reader 0"] + ["BrainCodes 0"] * bool(self.bc), {}
            for (n, how), r in zip(
                jobs,
                prepare.ahead(
                    [(self.file(TESTS[test].source, n), how) for n, how in jobs],
                    lambda job: tamper.disturbed_recording(*job),
                ),
            ):
                for s, v in self.black_boxes(r, systems).items():
                    keep[f"{how}/{s}/{n}"] = v
            for (n, how), (points, lead, known) in zip(jobs, cards):
                keep |= {f"{how}/card/{n}": points, f"{how}/lead/{n}": lead, f"{how}/known/{n}": known}
            np.savez(file, **keep)

    # ---- how many labelled nights are needed? ----
    def curve(self) -> None:
        file = self.raw / "curve.npz"
        if file.exists() or not self.cfg.curve:
            return
        base, train, more = (
            R.load(self.models / "reader.pt", self.device),
            self.split["train"],
            self.split["unlabelled"][:300],
        )
        lines, tests = KINDS["full"].lines(), [t for t in ("boston", "hague") if t in self.tests]
        A, B = (
            [sheet.values(s, lines) for s in prepare.sheets(self.data, "challenge", part)[0]] for part in (train, more)
        )
        T = {
            t: [
                (n, sheet.values(s, lines), y)
                for n, s, y in zip(self.tests[t], *prepare.sheets(self.data, TESTS[t].source, self.tests[t])[:2])
            ]
            for t in tests
        }
        choices = json.loads((self.out / "cards" / "choices.json").read_text())["full"]
        smooth = {
            w: max((v for v in choices["tried"] if v["teacher"] == w), key=lambda v: v["validation_kappa"])["smooth"]
            for w in ("experts", "reader")
        }
        frozen = {"reader, frozen": "reader"} | ({"BrainCodes, frozen": "braincodes"} if self.bc else {})
        settings = {w: json.loads((self.out / "logs" / f"probe_{w}.json").read_text()) for w in frozen.values()}
        keep: dict[str, np.ndarray] = {}

        def use_cards(name: str, tables, labels, how: float) -> None:
            c = card.fit(
                tables,
                labels,
                lines,
                STAGES,
                keep=self.cfg.keep,
                smooth=how,
                steps_=self.cfg.card_steps,
                device=self.device,
            )
            at = [lines.index(v) for v in c.lines]
            for t in tests:
                keep[f"{name}/{t}"] = np.stack([table(y, c.totals(v[:, at]).argmax(1)) for _, v, y in T[t]])

        for n, times in sorted(self.cfg.curve.items()):
            for draw in range(times if n < len(train) else 0):
                pick = np.sort(np.random.default_rng(1000 + draw).permutation(len(train))[:n])
                names, labels = [train[i] for i in pick], [self.labels[train[i]] for i in pick]
                say(f"learning from {n} nights ({draw + 1} of {times})")
                use_cards(f"card/{n}/{draw}", [A[i] for i in pick], labels, smooth["experts"])
                probes = {}
                for which, s in settings.items():
                    probes[which] = probe.train(
                        [np.load(self.frozen(which, m)) for m in names],
                        labels,
                        5,
                        s["decay"],
                        s["hidden"],
                        self.device,
                        self.cfg.probe_steps,
                    )
                steps = max(4, min(self.cfg.teach_steps, round(self.cfg.teach_steps * (n / len(train)) ** 0.5)))
                j, _ = self._teach(base, names, steps, self.cfg.curve_minutes, 50 + draw)
                opinion = [
                    np.exp(j.answers(r, r.channels, self.device))
                    for r in prepare.ahead(self.files(names + self.split["unlabelled"][:300]), Recording.load)
                ]
                use_cards(f"card taught by the reader/{n}/{draw}", [A[i] for i in pick] + B, opinion, smooth["reader"])
                for t in tests:
                    rows: dict[str, list] = {s: [] for s in ("reader", *frozen)}
                    for r in prepare.ahead([self.file(TESTS[t].source, m) for m in self.tests[t]], Recording.load):
                        rows["reader"].append(table(r.y, j.answers(r, r.channels, self.device).argmax(1)))
                        for system, which in frozen.items():
                            h = self._described(which, base, r)
                            rows[system].append(table(r.y, probe.read(probes[which], h, self.device).argmax(1)))
                    keep |= {f"{s}/{n}/{draw}/{t}": np.stack(v) for s, v in rows.items()}
        np.savez(file, **keep)

    @torch.no_grad()
    def _described(self, which: str, base: R.Reader, r: Recording) -> np.ndarray:
        """The frozen description of a test night; kept, because the learning curve needs it several times."""
        file = self.frozen(which, f"test_{r.name}")
        if not file.exists():
            if which == "reader":
                h = training.averages(base, r, r.channels, self.device)
            else:
                head = tuple(c for c in r.channels if c in braincodes.AREA)
                h = torch.cat(
                    [
                        self._nets["BrainCodes frozen body"].averages(p.to(self.device), head)
                        for p in torch.from_numpy(self._codes(r, head)).split(braincodes.MOST)
                    ]
                )
            np.save(file, h.flatten(1).cpu().numpy().astype(np.float16))
        return np.load(file)

    # ---- further questions ----
    def more(self) -> None:
        from . import evidence, small, speed

        if "home" in self.tests and not (self.raw / "evidence.npz").exists():
            say("does the proof point at spindles that experts marked?")
            c, j = self.card("front pair"), load_judge(self.models / "judge_0.pt", self.device)
            keep = {}
            for n in self.tests["home"]:
                v = sheet.values(prepare.sheets(self.data, "prefsleep", [n])[0][0], c.lines)
                keep |= {
                    f"{n}/{k}": a
                    for k, a in evidence.night(Recording.load(self.file("prefsleep", n)), v, c, j, self.device).items()
                }
            np.savez(self.raw / "evidence.npz", **keep)
        for source, run in (("newborn", small.newborns), ("eegmat", small.arithmetic)):
            if source in self.cfg.sources and prepare.names(self.data, source):
                say(
                    {
                        "newborn": "newborns: how badly is the brain affected?",
                        "eegmat": "mental arithmetic, a test from the BrainCodes paper",
                    }[source]
                )
                run(self.data, self.raw, self.bc)
        if not (self.out / "speed.json").exists():
            say("speed on one processor core")
            self.note("speed.json", speed.measure(self))
