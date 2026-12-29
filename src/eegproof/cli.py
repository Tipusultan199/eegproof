"""Command line.

``eegproof run`` does the whole study; ``eegproof prove`` and ``eegproof verify`` work on your own recordings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .machine import cpus, end_with, memory_gb

STAGES = ("fetch", "pretrain", "teach", "braincodes", "cards", "answers", "attacks", "more", "curve", "report")
DATA_CODE = ("edf", "prepare", "ruler", "sheet", "signals", "sources", "web")
# these come from Zenodo, the slowest server: they are fetched in the background, small ones first
SLOW = ("prefsleep", "newborn", "dod")
PAUSES = (60, 300, 900)  # seconds to wait when a server does not answer, before the next attempt
STUDY_CODE = (
    *DATA_CODE,
    "braincodes",
    "card",
    "checker",
    "config",
    "evidence",
    "probe",
    "reader",
    "small",
    "speed",
    "stats",
    "study",
    "tamper",
    "training",
)
# earlier versions of the code -> this one, which gives the same answers (docs/ANALYSIS_PLAN.md, changes)
SAME = {"f0ba4ac110": "d5fda688d3", "f3086a2dc3": "d5fda688d3"}


def code_id(names: tuple[str, ...] = STUDY_CODE) -> str:
    """Short fingerprint of the code that makes the numbers, so that results can be traced to it."""
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + (Path(__file__).parent / f"{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def _stage(name: str) -> None:
    print(f"\n== {name}  ({time.strftime('%a %H:%M:%S')})", flush=True)


def _settle(out: Path, cfg) -> None:
    """Results made with other settings or other code are never mixed: the older folder is renamed, not overwritten."""
    mine, path = json.loads(json.dumps({**cfg.dump(), "code": code_id()})), out / "config.json"
    if path.exists():
        before = json.loads(path.read_text(encoding="utf-8"))
        if before == mine:
            return
        if SAME.get(before["code"]) == mine["code"] and before | {"code": mine["code"]} == mine:
            print(
                f"  started with version {before['code']} of the study code; version {mine['code']} gives the same"
                " answers, so everything finished is kept"
            )
            path.write_text(json.dumps(mine, indent=1), encoding="utf-8")
            return
        old = out.with_name(f"{out.name}.before-{time.strftime('%m%d-%H%M%S')}")
        out.rename(old)
        print(f"  the settings or the code changed: earlier results are now in {old}")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mine, indent=1), encoding="utf-8")


def _device(wanted: str | None) -> str:
    import torch

    return wanted or ("cuda" if torch.cuda.is_available() else "cpu")


def _root(cfg, source: str) -> str | None:
    if not cfg.roots:
        return None
    return str(Path(cfg.roots) / source / ("prefSLEEP-8.zip" if source == "prefsleep" else ""))


def _some(cfg, source: str):
    """In small studies: the first recordings of each kind."""
    if source == "challenge" and cfg.challenge:
        return lambda items: [
            i
            for part, n in zip(("training/", "test/"), cfg.challenge)
            for i in sorted(v for v in items if v.startswith(part))[:n]
        ]
    if source == "dod" and cfg.few:
        return lambda items: [i for part in ("dodh/", "dodo/") for i in items if i.startswith(part)][
            :: max(1, len(items) // cfg.few)
        ][: cfg.few]
    if source in ("newborn", "eegmat"):
        return None  # small anyway
    return (lambda items: items[: cfg.few]) if cfg.few else None


def _stored(folder: Path) -> None:
    """Signals and labels that another version of the program stored are not used, because they can be different."""
    note, mine = folder / "code.txt", code_id(DATA_CODE)
    before = note.read_text().strip() if note.exists() else mine
    if mine not in (before, SAME.get(before)):
        raise SystemExit(
            f"The recordings in {folder} were stored by another version of this program. Move that folder away, or use"
            " --data with a new one."
        )


def _fetch(cfg, folder: Path, sources: list[str]) -> None:
    from . import prepare

    folder.mkdir(parents=True, exist_ok=True)
    _stored(folder)
    (folder / "code.txt").write_text(code_id(DATA_CODE))
    trouble = []
    for s in sources:
        for pause in (*PAUSES, None):
            try:
                prepare.fetch(s, folder, _root(cfg, s), some=_some(cfg, s))
                break
            except SystemExit as e:
                if pause is None or not isinstance(e, prepare.NotNow):
                    trouble.append(str(e))
                    break
                print(f"  {e}\n  {time.strftime('%H:%M:%S')}  the next attempt is in {pause // 60} min", flush=True)
                time.sleep(pause)
    if trouble:
        raise SystemExit(
            "\n".join(trouble)
            + "\nWhat has arrived is kept. Run the same command again later: it fetches only what is missing."
        )


def _missing(folder: Path, sources: list[str]) -> list[str]:
    return [s for s in sources if not (folder / s / "complete.txt").exists()]


def run(a) -> None:
    from .config import Config

    cfg = Config.load(a.config)
    folder, out, todo = Path(a.data or f"data/{cfg.name}"), Path(a.out or f"results/{cfg.name}"), a.stages or STAGES
    helper = None
    if "fetch" in todo and _missing(folder, cfg.sources):
        _stage("1/8 fetching the recordings (this can be stopped and started again)")
        _fetch(cfg, folder, [])
        if later := _missing(folder, [s for s in SLOW if s in cfg.sources]):  # the networks can train without these
            Path("logs").mkdir(exist_ok=True)
            with open(f"logs/{cfg.name}-background.log", "a") as log:
                helper = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "eegproof.cli",
                        "fetch",
                        "-c",
                        a.config,
                        "--data",
                        str(folder),
                        "--helper-of",
                        str(os.getpid()),
                        *later,
                    ],
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
        _fetch(cfg, folder, [s for s in cfg.sources if s not in SLOW])
        if cfg.braincodes_seeds:
            from .braincodes import get

            try:
                get(folder / "braincodes")  # now, so that hours of training do not end at a server that is down
            except OSError as e:
                print(f"  BrainCodes could not be fetched yet: {e}", flush=True)
    if set(todo) - {"fetch", "report"}:
        _settle(out, cfg)
        _study(a, cfg, folder, out, todo, helper)
    if helper:
        helper.wait()
    if "report" in todo:
        finish(folder, out, a.zip)


def _study(a, cfg, folder: Path, out: Path, todo, helper) -> None:
    import torch

    from .study import Study

    device, clock = _device(a.device), out / "seconds.json"
    spent = json.loads(clock.read_text()) if clock.exists() else {}
    titles = dict(
        pretrain="2/8 the reader learns to fill in hidden pieces, without labels",
        teach="3/8 the reader learns sleep stages",
        braincodes="4/8 BrainCodes, frozen and trained further",
        cards="5/8 the points cards",
        answers="6/8 all systems on all tests",
        attacks="7/8 attacks on the proofs",
        more="7/8 spindles, newborns, mental arithmetic, speed",
        curve="7/8 how many labelled nights are needed?",
    )
    study = Study(cfg, folder, out, device)
    if device != "cpu":
        # Fourier transforms need a little memory that does not come from PyTorch
        torch.cuda.set_per_process_memory_fraction(0.93)
    for name, title in titles.items():
        if name not in todo:
            continue
        if name == "answers" and helper and helper.poll() is None:
            _stage("waiting for the last recordings")
            helper.wait()
        if name == "answers" and (gone := _missing(folder, cfg.sources)):
            print(
                f"  not complete and left out: {', '.join(gone)} (see the logs folder; run the same command again later"
                " to add them)"
            )
        _stage(title)
        t = time.time()
        getattr(study, name)()
        spent[name] = round(spent.get(name, 0) + time.time() - t)
        clock.write_text(json.dumps(spent))
        (out / "machine.json").write_text(json.dumps(_machine(spent), indent=1), encoding="utf-8")
        if device != "cpu":
            print(
                f"  {time.strftime('%H:%M:%S')}  done, with at most {torch.cuda.max_memory_allocated() / 1e9:.0f} GB of"
                " GPU memory",
                flush=True,
            )
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def _machine(spent: dict) -> dict:
    import numpy
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU run)"
    return {
        "GPU": gpu,
        "CPU cores used": cpus(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "NumPy": numpy.__version__,
        "Code fingerprint": code_id(),
        "Hours": round(sum(spent.values()) / 3600, 1),
    }


def finish(folder: Path, out: Path, name: str | None = None) -> None:
    from .report import report

    _stored(folder)
    _stage("8/8 statistics, figures and tables")
    report(out, folder, code_id())
    pack(out, name)


def pack(out: Path, name: str | None = None) -> Path:
    """One ZIP to take home: tables, figures, cards, the trained reader, logs, and one excerpt for the demo page.

    No other recordings, no answers for single epochs.
    """
    where = Path(name or f"results_{out.name}.zip")
    files = {
        f"{out.name}/{p.relative_to(out).as_posix()}": p
        for p in sorted(out.rglob("*"))
        if p.is_file() and "raw" not in p.relative_to(out).parts
    }
    files |= {f"{out.name}/logs/{p.name}": p for p in sorted(Path("logs").glob(f"{out.name}-*"))}
    if (best := out / "raw" / "models" / "judge_0.pt").exists():
        files[f"{out.name}/models/reader.pt"] = best
    with zipfile.ZipFile(where, "w", zipfile.ZIP_DEFLATED) as z:
        for place, p in files.items():
            z.write(p, place)
    print(f"  {where.resolve()} ({where.stat().st_size / 1e6:.1f} MB, {len(files)} files)", flush=True)
    return where


def _gpu_in_session() -> bool:
    try:
        return "GPU" in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return False


def _left_behind(nights: int = 40) -> float:
    """GB of GPU memory that stay in use when nights of many different lengths are filtered one after the other.

    This must not add up.
    """
    import torch

    from .braincodes import BrainCodes

    used = []
    for i in range(nights):
        BrainCodes.prepare(None, torch.zeros(6, 2_600_000 + 7013 * i, device="cuda"))
        free, whole = torch.cuda.mem_get_info()
        used.append((whole - free - torch.cuda.memory_reserved()) / 1e9)
    return max(used[nights // 2 :]) - max(used[: nights // 2])


def check(a) -> None:
    """Is everything ready?

    One line per item; nothing is changed, and only a few megabytes are read to test the connections.
    """
    import torch

    from .sources import PHYSIONET, SOURCES, ZENODO
    from .web import fetch

    ok = True

    def line(good: bool | None, text: str) -> None:
        nonlocal ok
        ok &= good is not False
        print(f"  {'ok ' if good else 'NO ' if good is False else '-- '} {text}", flush=True)

    line(sys.version_info >= (3, 11), f"Python {platform.python_version()}")
    if torch.cuda.is_available():
        free, whole = (v / 1e9 for v in torch.cuda.mem_get_info())
        x = torch.randn(512, 512, device="cuda")
        line(
            bool(torch.isfinite(x @ x).all()) and free > 30,
            f"GPU {torch.cuda.get_device_name(0)}, {free:.0f} of {whole:.0f} GB free (about 30 needed), PyTorch"
            f" {torch.__version__}",
        )
        if free > 30:
            more = _left_behind()
            line(
                more < 1,
                f"nights of 40 different lengths, one after the other, leave {max(more, 0):.1f} GB behind in the GPU",
            )
    elif _gpu_in_session():
        line(
            False,
            f"PyTorch {torch.__version__} cannot use this machine's GPU. Install another build, for example: "
            " TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh",
        )
    else:
        line(False, "no GPU in this session: the networks would take weeks. Start a session with one GPU.")
    for package in ("h5py", "einops", "sklearn", "matplotlib", "yaml"):
        try:
            __import__(package)
        except ImportError:
            line(False, f"the package {package} is missing: run  bash hpc/setup_env.sh")
    servers = {
        "PhysioNet": (
            f"{PHYSIONET}/challenge-2018/1.0.0/training/tr03-0005/tr03-0005.mat",
            32 << 20,
            [s for s, c in SOURCES.items() if c.root.startswith(PHYSIONET)],
        ),
        "OpenNeuro": ("https://s3.amazonaws.com/openneuro.org/ds005555/participants.tsv", None, ["boas"]),
        "Zenodo": (f"{ZENODO}/15900394/files/dodh.zip/content", 1 << 20, list(SLOW)),
        "GitHub": (
            "https://raw.githubusercontent.com/microsoft/BrainCodes/b075ec094633f0cc5293681030d1e00dc1cb9e18/README.md",
            None,
            ["braincodes"],
        ),
    }
    stored = lambda s: (
        Path("data/main") / s / ("BioCodec-release/biocodec_ckpt.pt" if s == "braincodes" else "complete.txt")
    ).exists()
    answered = []
    for name, (url, size, sources) in servers.items():
        if all(map(stored, sources)):
            continue
        try:
            t = time.time()
            n = len(fetch(url, 0, size, tries=2))
            line(
                True,
                f"{name} answers"
                + (f", {n / 1e6 / (time.time() - t):.0f} MB/s with one connection" if n > 1e7 else ""),
            )
            answered.append(True)
        except OSError as e:
            line(None, f"{name} does not answer right now; the study tries several times: {e}")
            answered.append(False)
    if answered and not any(answered):
        line(False, "no server answers: this session seems to have no internet connection")
    elif not answered:
        line(True, "all recordings are stored in data/main")
    free = shutil.disk_usage(".").free / 1e9
    there = sum(p.stat().st_size for p in Path("data").rglob("*.npz")) / 1e9 if Path("data").exists() else 0
    line(free > 130 - there, f"free disk space {free:.0f} GB (about {max(130 - there, 1):.0f} needed)")
    line(
        memory_gb() > 40, f"{cpus()} CPU cores and {memory_gb():.0f} GB memory for this session (at least 40 GB needed)"
    )
    print("ready" if ok else "not ready yet")
    raise SystemExit(0 if ok else 1)


# ---- your own recordings ----
def _own(a):
    """An EDF file with the channels that the person named
    -> microvolts at 100 Hz, and the points card for these places.
    """
    import numpy as np

    from .checker import Card
    from .edf import Edf
    from .signals import to_100hz

    e = Edf(Path(a.recording).read_bytes())
    wanted = {"F4": a.front, "C4": a.middle, "O2": a.back, "E1": a.eye, "chin": a.chin}
    wanted = {k: v for k, v in wanted.items() if v}
    unknown = [v for v in wanted.values() if v not in e.labels]
    if unknown:
        raise SystemExit(f"This file has no channel {unknown[0]!r}. It has: {', '.join(e.labels)}")
    places = {
        "full": {"F4", "C4", "O2", "E1", "chin"},
        "no eye": {"F4", "C4", "O2", "chin"},
        "head only": {"F4", "C4", "O2"},
        "front": {"F4"},
    }
    key = next((k for k, need in places.items() if need == set(wanted)), None)
    if key is None:
        raise SystemExit(
            "There is a points card for: front; front, middle, back; the same with chin; the same with chin and eye."
        )
    file = Path(a.cards) / f"{key}.json"
    if not file.exists():
        raise SystemExit(
            f"There is no points card at {file}. The study writes them (eegproof run); name their folder with --cards."
        )
    x = np.stack([to_100hz(e.signal(v), e.rate(v)) for v in wanted.values()])
    return x, tuple(wanted), Card.load(file)


def _count(verdict: list[str]) -> None:
    for v in sorted(set(verdict), key=lambda v: -verdict.count(v)):
        print(f"{verdict.count(v):6d}  {v}")


def prove(a) -> None:
    from . import checker

    x, channels, card = _own(a)
    claim = checker.proof(x, channels, card)
    where = Path(a.proof or Path(a.recording).with_suffix(".proof.json"))
    where.write_text(
        json.dumps(
            dict(
                card=claim["card"],
                answers=claim["answers"].tolist(),
                readings=[[float(f"{v:.5g}") for v in row] for row in claim["readings"]],
            )
        ),
        encoding="utf-8",
    )
    verdict = checker.check(claim, x, channels, card)
    print(f"{len(verdict)} answers for 30 seconds each. The proof is in {where}")
    _count(verdict)
    if a.epoch is not None:
        why = checker.reasons(claim["readings"], a.epoch - 1, card)
        print(
            f"\nEpoch {a.epoch}: {why['answer']} and not {why['instead_of']}, {verdict[a.epoch - 1]}."
            f" {why['lead']:+.0f} points ahead, {why['neighbours']:+.0f} of them from the neighbouring epochs. The"
            " strongest reasons:"
        )
        for w in why["lines"]:
            print(f"  {w['points']:+4d}  {w['line']}: {w['reading']:.3g} {w['unit']}")


def verify(a) -> None:
    import numpy as np

    from . import checker

    x, channels, card = _own(a)
    d = json.loads(Path(a.proof).read_text(encoding="utf-8"))
    verdict = checker.check(
        dict(card=d["card"], answers=np.array(d["answers"]), readings=np.array(d["readings"])), x, channels, card
    )
    _count(verdict)
    raise SystemExit(any(v.startswith("rejected") for v in verdict))


def main(words: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="eegproof", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("run", help="the whole study, or some of its stages; finished work is never repeated")
    c.add_argument("-c", "--config", default="configs/main.yaml")
    c.add_argument("--data", help="folder of the stored recordings (default data/<name>)")
    c.add_argument("--out", help="results folder (default results/<name>)")
    c.add_argument("--stages", nargs="+", choices=STAGES)
    c.add_argument("--device", help="cuda or cpu")
    c.add_argument("--zip", help="name of the results ZIP")
    c = sub.add_parser("fetch", help="fetch some of the datasets")
    c.add_argument("sources", nargs="+")
    c.add_argument("-c", "--config", default="configs/main.yaml")
    c.add_argument("--data")
    # the process that started this one: they end together
    c.add_argument("--helper-of", type=int, help=argparse.SUPPRESS)
    c = sub.add_parser("report", help="statistics, figures, tables and ZIP again")
    c.add_argument("--data", default="data/main")
    c.add_argument("--out", default="results/main")
    sub.add_parser("check", help="is this computer ready for the study?")
    c = sub.add_parser("demo", help="build the demo page (one HTML file) from the excerpt that the study wrote")
    c.add_argument("--clip", default="results/main/demo_clip.npz")
    c.add_argument("--where", default="docs/demo.html")
    c.add_argument("--note", default="", help="a remark at the top of the page")
    c = sub.add_parser("try", help="the whole study in small on made-up recordings, without any dataset (some minutes)")
    c.add_argument("--where", default="data/try")
    c.add_argument("--braincodes", action="store_true", help="also fetch and use the weights of BrainCodes (20 MB)")
    for name, text in (("prove", "sleep stages with proofs for your own EDF file"), ("verify", "check such a proof")):
        c = sub.add_parser(name, help=text)
        c.add_argument("recording", help="an EDF file")
        if name == "verify":
            c.add_argument("proof", help="the file that 'prove' wrote")
        for place, example in (
            ("front", "F4-M1"),
            ("middle", "C4-M1"),
            ("back", "O2-M1"),
            ("eye", "E1-M2"),
            ("chin", "chin EMG"),
        ):
            c.add_argument(
                f"--{place}", metavar="CHANNEL", help=f"name of the channel in the file, for example {example}"
            )
        c.add_argument("--cards", default=str(Path(__file__).parent / "cards"), help="folder with the points cards")
        if name == "prove":
            c.add_argument("--proof", help="where to write the proof")
            c.add_argument("--epoch", type=int, help="also explain this epoch (the first is 1)")
    a = p.parse_args(words)
    if a.command == "fetch":
        from .config import Config

        if a.helper_of:
            end_with(a.helper_of)
        cfg = Config.load(a.config)
        _fetch(cfg, Path(a.data or f"data/{cfg.name}"), a.sources)
    elif a.command == "report":
        finish(Path(a.data), Path(a.out))
    elif a.command == "demo":
        from .demo import build

        print(json.dumps(build(Path(a.clip), Path(a.where), a.note), indent=1))
    elif a.command == "try":
        from .fake import tour

        tour(Path(a.where), a.braincodes)
    else:
        dict(run=run, check=check, prove=prove, verify=verify)[a.command](a)


if __name__ == "__main__":
    main()
