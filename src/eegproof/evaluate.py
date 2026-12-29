"""From stored answers to numbers: every comparison of the analysis plan, with intervals over people."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np

from . import prepare, sheet
from . import stats as S
from .checker import Card
from .config import Config
from .evidence import summary
from .sources import SOURCES, STAGES
from .study import TESTS

MAIN = (
    "card",
    "BrainCodes",
    "BrainCodes, frozen",
    "reader",
    "reader, frozen",
    "card, no microvolts",
    "card, head only",
    "reader, head only",
)
KAPPA = 1  # place of Cohen's kappa in stats.NAMES


def _share(people: list[str], up: list[np.ndarray], down: list[np.ndarray]) -> dict:
    """How many of the epochs in ``down`` are also in ``up`` (one array of True and False per recording), with an
    interval over people.
    """
    return S.ratio(people, [int(u.sum()) for u in up], [int(d.sum()) for d in down])


def best_start(answer: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    """The answers of a system for one recording are moved along the labels, by up to half of the recording.

    -> (epochs, kappa there, kappa without moving) for the place where they fit best.
    """
    n = len(y)
    count = lambda labels, answers: np.correlate(labels * 1.0, answers * 1.0, "full")
    every, scored = np.ones(n), y >= 0
    total = np.maximum(count(scored, every), 1)
    right = sum(count(y == k, answer == k) for k in range(5)) / total
    chance = sum(count(y == k, every) * count(scored, answer == k) for k in range(5)) / total**2
    kappa = np.where(total >= max(1, scored.sum() / 2), (right - chance) / np.maximum(1 - chance, 1e-9), 0)
    best = int(kappa.argmax())
    return best - (n - 1), float(kappa[best]), float(kappa[n - 1])


def _round(v, digits: int = 4):
    if isinstance(v, dict):
        return {str(k): _round(w, digits) for k, w in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_round(w, digits) for w in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), digits) if np.isfinite(v) else None
    return v.item() if isinstance(v, np.generic) else v


class Evaluation:
    def __init__(self, data: Path, out: Path):
        self.data, self.out, self.raw = data, out, out / "raw"
        known = {k: v for k, v in json.loads((out / "config.json").read_text()).items() if k != "code"}
        self.cfg = Config(**known)
        self.split = prepare.split(data, self.cfg.test, self.cfg.check)
        self.tests: dict[str, dict] = {}
        for key, t in TESTS.items():
            names = self.split["test"] if key == "boston" else [n for n in prepare.names(data, t.source) if t.part in n]
            if names and (self.raw / "answers" / "card" / f"{key}.npz").exists():
                sheets, y, people = prepare.sheets(data, t.source, names)
                self.tests[key] = dict(
                    names=names,
                    people=people,
                    experts=y,
                    y=[prepare.one_opinion(v) for v in y],
                    silent=int(sum(sheet.silent(s).sum() for s in sheets)),
                )

    def answers(self, system: str, test: str) -> list[list[np.ndarray]] | None:
        """For each trained copy of a system: one array (epochs, 5) per recording.

        Cards give points, networks logarithms of chances.
        """
        places = [self.raw / "answers" / system / f"{test}.npz"] + [
            self.raw / "answers" / f"{system} {s}" / f"{test}.npz" for s in range(9)
        ]
        out = []
        for f in places:
            if f.exists():
                with np.load(f) as z:
                    out.append([z[n] if n in z.files else z[f"{n}/points"] for n in self.tests[test]["names"]])
        return out or None

    def of_card(self, test: str, what: str) -> list[np.ndarray]:
        """What the checker found for each recording: ``lead`` (guaranteed lead in points), ``known`` (usual
        recording?), ``known_at_home``, ``night``.
        """
        with np.load(self.raw / "answers" / "card" / f"{test}.npz") as z:
            return [z[f"{n}/{what}"] for n in self.tests[test]["names"]]

    def safe(self, test: str) -> list[np.ndarray]:
        """(epochs,) True for proven answers: they cannot change within the limits, and the recording is of a kind that
        the card knows.
        """
        return [(a > 0) & b for a, b in zip(self.of_card(test, "lead"), self.of_card(test, "known"))]

    def tables(self, system: str, test: str) -> np.ndarray | None:
        """(recordings, 5, 5) counts; the average over the trained copies, so this is what one copy does on average."""
        copies = self.answers(system, test)
        if copies is None:
            return None
        return np.mean([[S.table(y, p.argmax(1)) for y, p in zip(self.tests[test]["y"], c)] for c in copies], 0)

    # ---- question 1: how good are the answers? ----
    def scores(self) -> dict:
        out = {}
        for test, t in self.tests.items():
            rows = {}
            for system in MAIN:
                c = self.tables(system, test)
                if c is not None:
                    total = c.sum(0)
                    rows[system] = {n: S.score(t["people"], c, i) for i, n in enumerate(S.NAMES)} | {
                        "F1 of each stage": dict(zip(STAGES, S.each_answer(total)))
                    }
                    copies = self.answers(system, test)
                    if len(copies) > 1:
                        rows[system]["kappa of each copy"] = [
                            float(S.scores(sum(S.table(y, p.argmax(1)) for y, p in zip(t["y"], c)))[KAPPA])
                            for c in copies
                        ]
            out[test] = dict(
                title=TESTS[test].title,
                recordings=len(t["names"]),
                people=len(set(t["people"])),
                epochs=int(sum((y >= 0).sum() for y in t["y"])),
                silent=t["silent"],
                systems=rows,
            )
        return out

    def comparisons(self) -> dict:
        """Differences in kappa on the same people.

        The first family is the one that the plan names as the main result.
        """
        families = {
            "main": [("card", "BrainCodes"), ("card", "BrainCodes, frozen"), ("card", "reader")],
            "brain channels only": [("card, head only", "BrainCodes"), ("reader, head only", "BrainCodes")],
            "microvolts": [("card", "card, no microvolts")],
        }
        out = {}
        for family, rows in families.items():
            found = {}
            for test, t in self.tests.items():
                for a, b in rows:
                    A, B = self.tables(a, test), self.tables(b, test)
                    if A is not None and B is not None:
                        found[f"{test}: {a} - {b}"] = S.difference(t["people"], A, B, KAPPA)
            fixed = S.holm({k: v["p"] for k, v in found.items() if k.split(":")[0] in ("boston", "hague")})
            out[family] = {k: v | ({"p corrected": fixed[k]} if k in fixed else {}) for k, v in found.items()}
        return out

    # ---- question 2: what is a proof worth? ----
    def proven(self) -> dict:
        out = {}
        for test, t in self.tests.items():
            y, people, safe = t["y"], t["people"], self.safe(test)
            card = [p.argmax(1) for p in self.answers("card", test)[0]]
            boxes = {n: a[0] for n in ("reader", "BrainCodes") if (a := self.answers(n, test))}
            seen, share = [v >= 0 for v in y], partial(_share, people)
            yes, no = [s & k for s, k in zip(safe, seen)], [~s & k for s, k in zip(safe, seen)]
            yes_right, no_right = ([u & (a == v) for u, a, v in zip(part, card, y)] for part in (yes, no))
            rows: dict = {
                "proven": share(yes, seen),
                "proven answers right": share(yes_right, yes),
                "other answers right": share(no_right, no),
                "proven answers right - others": self._gap(people, yes_right, yes, no_right, no),
                "all answers right": share([k & (a == v) for k, a, v in zip(seen, card, y)], seen),
            }
            # what the last question of the checker costs and brings: without it, with it, and after getting to know the
            # laboratory
            firm = [v > 0 for v in self.of_card(test, "lead")]
            for name, use in (
                ("guarantee alone", firm),
                (
                    "after getting to know the laboratory",
                    [f & k for f, k in zip(firm, self.of_card(test, "known_at_home"))],
                ),
            ):
                rows[name] = {
                    "share": share([u & k for u, k in zip(use, seen)], seen),
                    "right": share(
                        [u & k & (a == v) for u, k, a, v in zip(use, seen, card, y)], [u & k for u, k in zip(use, seen)]
                    ),
                }
            rows["usual nights"] = float(np.mean([bool(v) for v in self.of_card(test, "night")]))
            # the whole system: the reader answers, and a proof is only given when the card says the same
            if "reader" in boxes:
                r = [p.argmax(1) for p in boxes["reader"]]
                both = [s & (a == b) for s, a, b in zip(safe, card, r)]
                rows["reader with proof"] = {
                    "proven": share([s & k for s, k in zip(both, seen)], seen),
                    "proven answers right": share(
                        [s & k & (a == v) for s, k, a, v in zip(both, seen, r, y)], [s & k for s, k in zip(both, seen)]
                    ),
                    "other answers right": share(
                        [~s & k & (a == v) for s, k, a, v in zip(both, seen, r, y)],
                        [~s & k for s, k in zip(both, seen)],
                    ),
                    "all answers right": share([k & (a == v) for k, a, v in zip(seen, r, y)], seen),
                }
            # the same number of answers, picked by how sure a network says it is
            n = sum(int(u.sum()) for u in yes)
            for name, a in boxes.items():
                sure = np.concatenate([p.max(1)[k] for p, k in zip(a, seen)])
                line = np.sort(sure)[::-1][max(n - 1, 0)]
                top = [(p.max(1) >= line) & k for p, k in zip(a, seen)]
                right = [u & (p.argmax(1) == v) for u, p, v in zip(top, a, y)]
                rows[f"{name}, equally many answers it is most sure of, right"] = share(right, top)
                rows[f"proven answers right - {name}'s"] = self._gap(people, yes_right, yes, right, top)
            if t["experts"][0].ndim == 2:
                rows["experts"] = self._experts(test, card, safe)
            by_stage = {
                s: [
                    int(sum((u & k & (a == i)).sum() for u, k, a in zip(safe, seen, card))),
                    int(sum((k & (a == i)).sum() for k, a in zip(seen, card))),
                ]
                for i, s in enumerate(STAGES)
            }
            rows["proven, for each answer"] = {s: u / max(d, 1) for s, (u, d) in by_stage.items()}
            out[test] = rows
        return out

    @staticmethod
    def _gap(people, up_a, down_a, up_b, down_b, n: int = 10_000) -> dict:
        """Difference of two shares on the same people, with an interval."""
        s = lambda v: S.summed(people, np.array([int(w.sum()) for w in v], float))
        a, b, c, d, times = s(up_a), s(down_a), s(up_b), s(down_b), S.draws(people, n)[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            return dict(
                value=float(a.sum() / b.sum() - c.sum() / d.sum()),
                interval=S.interval((times @ a) / (times @ b) - (times @ c) / (times @ d)),
            )

    def _experts(self, test: str, card, safe) -> dict:
        """Five experts scored these nights. Do they agree with each other more often where the answer is proven?"""
        t = self.tests[test]
        up = {k: [] for k in ("proven", "others")}
        down, card_up, card_down = {k: [] for k in up}, {k: [] for k in up}, {k: [] for k in up}
        for e, a, s in zip(t["experts"], card, safe):
            pairs = [(i, j) for i in range(len(e)) for j in range(i)]
            for k, use in (("proven", s), ("others", ~s)):
                both = [(e[i] >= 0) & (e[j] >= 0) & use for i, j in pairs]
                up[k].append(np.array(sum(((e[i] == e[j]) & b).sum() for (i, j), b in zip(pairs, both))))
                down[k].append(np.array(sum(b.sum() for b in both)))
                card_up[k].append(np.array(sum(((v == a) & (v >= 0) & use).sum() for v in e)))
                card_down[k].append(np.array(sum(((v >= 0) & use).sum() for v in e)))
        total = lambda d: [np.array(sum(v[i] for v in d.values())) for i in range(len(safe))]
        r = lambda u, d: S.ratio(t["people"], [int(v) for v in u], [int(v) for v in d])
        return {
            "two experts agree, all answers": r(total(up), total(down)),
            "two experts agree, proven": r(up["proven"], down["proven"]),
            "two experts agree, others": r(up["others"], down["others"]),
            "card agrees with an expert, all answers": r(total(card_up), total(card_down)),
            "card agrees with an expert, proven": r(card_up["proven"], card_down["proven"]),
            "card agrees with an expert, others": r(card_up["others"], card_down["others"]),
        }

    # ---- question 3: does the guarantee hold, and what happens outside of it? ----
    def attacks(self) -> dict:
        out: dict = {}
        read = lambda name: [d for d in json.loads((self.raw / name).read_text()) if d["test"] in self.tests]
        within = read("within.json")
        keys = ("proven", "proven_changed", "others", "others_changed")
        out["within the limits"] = {
            "all": {k: sum(d[k] for d in within) for k in keys} | dict(recordings=len(within))
        } | {t: {k: sum(d[k] for d in within if d["test"] == t) for k in keys} for t in self.tests}
        forged = read("forged.json")
        out["forged sheets"] = {
            k: dict(rejected=sum(d[k][0] for d in forged), of=sum(d[k][1] for d in forged))
            for k in forged[0]
            if k not in ("test", "name")
        }
        out["disturbed"] = {
            t: self._disturbed(t)
            for t in ("boston", "hague")
            if t in self.tests and (self.raw / f"disturbed_{t}.npz").exists()
        }
        return out

    def _disturbed(self, test: str) -> dict:
        t = self.tests[test]
        truth, who = dict(zip(t["names"], t["y"])), dict(zip(t["names"], t["people"]))
        with np.load(self.raw / f"disturbed_{test}.npz") as z:
            got = {k: z[k] for k in z.files}
        names = sorted({k.split("/")[2] for k in got})
        people, seen, kinds = (
            [who[n] for n in names],
            [truth[n] >= 0 for n in names],
            list(dict.fromkeys(k.split("/")[0] for k in got)),
        )
        take, share = lambda how, system: [got[f"{how}/{system}/{n}"] for n in names], partial(_share, people)
        # a network counts as sure above the line that lets through as many answers as the card proves, on the
        # undisturbed recordings
        proven = lambda how: [(v > 0) & k for v, k in zip(take(how, "lead"), take(how, "known"))]
        n = sum(int((v & k).sum()) for v, k in zip(proven("none"), seen))
        line = {
            s: np.sort(np.concatenate([p.max(1)[k] for p, k in zip(take("none", s), seen)]))[::-1][max(n - 1, 0)]
            for s in ("reader 0", "BrainCodes 0")
            if f"none/{s}/{names[0]}" in got
        }
        out = {}
        for how in kinds:
            rows = {}
            for system in ("card", "card, guarantee alone", *line):
                p = take(how, system.split(",")[0])
                sure = (
                    proven(how)
                    if system == "card"
                    else (
                        [v > 0 for v in take(how, "lead")]
                        if "guarantee" in system
                        else [q.max(1) >= line[system] for q in p]
                    )
                )
                right = [(q.argmax(1) == truth[m]) & k for q, m, k in zip(p, names, seen)]
                before = [q.argmax(1) for q in take("none", system.split(",")[0])]
                rows[system.removesuffix(" 0")] = {
                    "right": share(right, seen),
                    "kappa": S.score(
                        people, np.stack([S.table(truth[m], q.argmax(1)) for m, q in zip(names, p)]), KAPPA
                    ),
                    "changed": share(
                        [q.argmax(1) != b for q, b in zip(p, before)], [np.ones(len(b), bool) for b in before]
                    ),
                    "sure": share([s & k for s, k in zip(sure, seen)], seen),
                    "sure and right": share([s & r for s, r in zip(sure, right)], [s & k for s, k in zip(sure, seen)]),
                }
            rows["card"]["changed although proven before"] = int(
                sum(
                    ((q.argmax(1) != b.argmax(1)) & (v > 0)).sum()
                    for q, b, v in zip(take(how, "card"), take("none", "card"), take("none", "lead"))
                )
            )
            out[how] = rows
        return out

    # ---- question 4: does the proof point at the right place? ----
    def evidence(self) -> dict | None:
        f = self.raw / "evidence.npz"
        if "home" not in self.tests or not f.exists():
            return None
        with np.load(f) as z:
            nights: dict[str, dict] = {}
            for k in z.files:
                n, what = k.rsplit("/", 1)
                nights.setdefault(n, {})[what] = z[k]
        return summary(list(nights.values()))

    # ---- question 5: two other uses ----
    def newborns(self) -> dict | None:
        f = self.raw / "newborn.npz"
        if not prepare.names(self.data, "newborn") or not f.exists():
            return None
        with np.load(f) as z:
            y, people, d = z["y"], z["people"].tolist(), {k: z[k] for k in z.files if "/" in k}
        one = np.eye(4)
        tables = {
            k[:-8]: np.mean([one[y][:, :, None] * one[p][:, None] for p in v], 0)
            for k, v in d.items()
            if k.endswith("/answers")
        }
        out = dict(
            hours=len(y),
            babies=len(set(people)),
            systems={
                k: dict(
                    right=S.score(people, c, 0),
                    balanced=S.score(people, c, 3),
                    one_grade_off_or_less=float(np.mean([np.abs(p - y) <= 1 for p in d[f"{k}/answers"]])),
                )
                for k, c in tables.items()
            },
        )
        pairs = [
            ("ruler", "ruler without microvolts"),
            ("ruler", "BrainCodes"),
            ("BrainCodes and loudness", "BrainCodes"),
            ("points card", "BrainCodes"),
        ]
        out["differences in balanced accuracy"] = {
            f"{a} - {b}": S.difference(people, tables[a], tables[b], 3) for a, b in pairs if {a, b} <= set(tables)
        }
        safe, right = d["points card/lead"] > 0, d["points card/answers"] == y
        out["points card"] = dict(
            proven=float(safe.mean()),
            proven_right=float(right[safe].mean()) if safe.any() else None,
            others_right=float(right[~safe].mean()) if (~safe).any() else None,
        )
        return out

    def arithmetic(self) -> dict | None:
        f = self.raw / "arithmetic.npz"
        if not prepare.names(self.data, "eegmat") or not f.exists():
            return None
        with np.load(f) as z:
            y, people, test, d = z["y"], z["people"], z["test"], {k: z[k] for k in z.files if "/" in k}
        who, out = np.unique(people), dict(
            windows=len(y), people=len(np.unique(people)), tested_as_published=int(len(np.unique(people[test])))
        )
        for part, use in (("published split", test), ("everybody", np.ones(len(y), bool))):
            keep = [p for p in who if use[people == p].all()]
            c = {
                n: np.stack([S.table(y[people == p], d[f"{n}/{part}"][people == p], 2) for p in keep])
                for n in ("ruler", "BrainCodes")
                if f"{n}/{part}" in d
            }
            out[part] = {n: S.score(keep, v, 3) for n, v in c.items()} | (
                {"ruler - BrainCodes": S.difference(keep, c["ruler"], c["BrainCodes"], 3)} if len(c) == 2 else {}
            )
        return out

    # ---- question 6: how many labelled nights? ----
    def curve(self) -> dict | None:
        f = self.raw / "curve.npz"
        if not f.exists():
            return None
        found: dict = {}
        with np.load(f) as z:
            for k in z.files:
                system, n, _, test = k.split("/")
                found.setdefault(test, {}).setdefault(system, {}).setdefault(int(n), []).append(z[k])
        every = len(self.split["train"])
        out = {}
        for test, systems in found.items():
            if test not in self.tests:
                continue
            people = self.tests[test]["people"]
            out[test] = {
                s: {n: S.score(people, np.mean(v, 0), KAPPA) for n, v in sorted(rows.items())}
                for s, rows in systems.items()
            }
            for s in ("card", "reader", "reader, frozen", "BrainCodes, frozen", "BrainCodes"):
                if (c := self.tables(s, test)) is not None:
                    out[test].setdefault(s, {})[every] = S.score(people, c, KAPPA)
        return out

    def moved(self, well: float = 0.4, better: float = 0.05) -> dict[str, dict]:
        """Do the labels start with the recording?

        If they do not, every system fails there in the same way, and a comparison of systems does not show it. A
        recording is named if the answers of the card and of the reader both fit well at the same other place, and
        better than where the labels are.
        """
        out = {}
        for test, t in self.tests.items():
            systems = [c[0] for s in ("card", "reader") if (c := self.answers(s, test))]
            found = {}
            for i, (name, y) in enumerate(zip(t["names"], t["y"])):
                places = [best_start(c[i].argmax(1), y) for c in systems]
                same = np.ptp([p for p, _, _ in places]) <= 1
                if same and all(there >= max(well, here + better) for _, there, here in places):
                    found[name] = dict(zip(("epochs", "kappa there", "kappa here"), places[-1]))
            out[test] = dict(recordings=len(t["names"]), better_elsewhere=found)
        return out

    def left_out(self) -> list[str]:
        """Recordings that arrived but could not be read."""
        files = [self.data / s / "left_out.txt" for s in self.cfg.sources]
        return [
            f"{f.parent.name}/{row}" for f in files if f.exists() for row in f.read_text(encoding="utf-8").splitlines()
        ]

    def missing(self) -> list[str]:
        """Datasets that never arrived completely: nothing of them is in the results."""
        return [SOURCES[s].title for s in self.cfg.sources if not (self.data / s / "complete.txt").exists()]

    def everything(self) -> dict:
        read = lambda name: (json.loads((self.out / name).read_text()) if (self.out / name).exists() else None)
        card = Card.load(self.out / "cards" / "full.json")
        return _round(
            dict(
                scores=self.scores(),
                comparisons=self.comparisons(),
                proven=self.proven(),
                attacks=self.attacks(),
                evidence=self.evidence(),
                newborns=self.newborns(),
                arithmetic=self.arithmetic(),
                curve=self.curve(),
                moved=self.moved(),
                missing=self.missing(),
                left_out=self.left_out(),
                speed=read("speed.json"),
                machine=read("machine.json"),
                choices=read("cards/choices.json"),
                nights={k: len(v) for k, v in self.split.items()},
                card=dict(name=card.name(), lines=len(card.lines), reach=card.reach),
            )
        )
