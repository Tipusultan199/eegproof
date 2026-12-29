"""Fetches the recordings, brings them to microvolts at 100 Hz, and reads them with the ruler.

Can be stopped and started again.
"""

from __future__ import annotations

import os
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import sheet
from .checker import Card
from .machine import cpus, memory_gb, pool
from .signals import pairs
from .sources import SOURCES

NIGHTS = ("challenge", "hmc", "boas", "dod", "sleepedf", "prefsleep")  # sources with sleep stages: these get a sheet
_open: dict[str, object] = {}
DOWN = 40  # so many failures in a row mean that the server is down


class NotNow(SystemExit):
    """A server did not answer. What has arrived is kept, and the same can be tried again later."""


def _save(place: Path, name: str, **arrays) -> None:
    place.mkdir(parents=True, exist_ok=True)
    part = place / f"{name}.part.npz"
    np.savez(part, **arrays)
    part.replace(place / f"{name}.npz")


def _one(source: str, item: str, root: str | None, folder: str) -> list[str]:
    """Runs in a worker process: one recording from the server to small files with the signals and the sheet."""
    if source not in _open:
        _open[source] = SOURCES[source](root)
    names, home = [], Path(folder) / source
    for r in _open[source].read(item):
        names.append(r.name)
        if source in NIGHTS:
            table = sheet.measure(r.volts(), r.channels)
            # nothing was recorded on the head: nobody could tell the stage from this recording
            r.y[..., sheet.silent(table)] = -1
            _save(home / "sheets", r.name, **table, y=r.y, person=np.array(r.person))
        r.save(home / "signals")
        if source == "challenge":  # the same nights once more, as if recorded between two electrodes on the head
            two = pairs(r)
            _save(home / "pairs", r.name, **sheet.measure(two.volts(), two.channels), y=r.y, person=np.array(r.person))
    return names


def _quiet() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"


def fetch(
    source: str,
    folder: Path,
    root: str | None = None,
    workers: int | None = None,
    some: Callable[[list[str]], list[str]] | None = None,
) -> None:
    """All recordings of one source, or those that ``some`` picks.

    Finished ones are listed in done.txt and never fetched twice.

    A file that arrived but cannot be read, for example because a channel is missing, is listed in left_out.txt. If
    these are more than 4 % of the source, the run stops, because then something else is wrong.
    """
    home = folder / source
    home.mkdir(parents=True, exist_ok=True)
    note, whole, odd = home / "done.txt", home / "complete.txt", home / "left_out.txt"
    if whole.exists():
        return
    try:
        items = SOURCES[source](root).items()
    except OSError as e:
        raise NotNow(f"The list of recordings of {source} could not be fetched:\n    {e}") from e
    items = some(items) if some else items
    done = {line.split("\t")[0] for line in note.read_text().splitlines()} if note.exists() else set()
    todo = [i for i in items if i not in done]
    print(f"  {time.strftime('%H:%M:%S')}  {source}: {len(items)} recordings, {len(todo)} to fetch", flush=True)
    if todo:
        # waiting for the server takes longer than the work, so there are more processes than cores; the files from
        # Dreem are very big
        n = workers or (3 if source == "dod" else max(1, min(2 * cpus(), 16, int(memory_gb() / 3))))
        t, last, failed, unreadable, in_a_row = time.time(), time.time(), [], [], 0
        with pool(min(n, len(todo)), _quiet) as helpers, note.open("a") as log:
            jobs = {helpers.submit(_one, source, i, root, str(folder)): i for i in todo}
            for k, job in enumerate(as_completed(jobs), 1):
                try:
                    log.write(f"{jobs[job]}\t{' '.join(job.result())}\n")
                    log.flush()
                    in_a_row = 0
                except (OSError, zlib.error) as e:
                    failed.append(f"{jobs[job]}: {e}")
                    in_a_row += 1
                    if in_a_row == DOWN:
                        helpers.shutdown(cancel_futures=True)
                        break
                except (ValueError, KeyError, StopIteration, IndexError) as e:
                    unreadable.append(f"{jobs[job]}: {type(e).__name__} {e}")
                if time.time() - last > 120 or k == len(todo):
                    left = (time.time() - t) / k * (len(todo) - k) / 60
                    print(
                        f"  {time.strftime('%H:%M:%S')}  {source}: {k} of {len(todo)}"
                        + (f", about {left:.0f} more minutes" if k < len(todo) else ""),
                        flush=True,
                    )
                    last = time.time()
        first = lambda rows: "\n    ".join(["", *rows[:5]])
        if len(unreadable) > len(items) // 25:
            raise SystemExit(
                f"{len(unreadable)} recordings of {source} could not be read. The first ones:{first(unreadable)}"
            )
        if failed:
            raise NotNow(
                f"{'Many' if in_a_row == DOWN else len(failed)} recordings of {source} could not be fetched. The first"
                f" ones:{first(failed)}"
            )
        if unreadable:
            print(f"  {source}: {len(unreadable)} recordings could not be read and are left out ({odd})", flush=True)
        odd.write_text("".join(f"{r}\n" for r in sorted(unreadable)), encoding="utf-8")
    whole.write_text(f"{len(items)}\n")


def names(folder: Path, source: str) -> list[str]:
    """Names of all stored recordings of a source, or none if it was never completed."""
    if not (folder / source / "complete.txt").exists():
        return []
    return sorted(
        {n for line in (folder / source / "done.txt").read_text().splitlines() for n in line.split("\t")[1].split()}
    )


def split(folder: Path, test: int, check: int) -> dict[str, list[str]]:
    """The nights from Boston: test, check (for settings), train, and unlabelled.

    The 90 nights that the method was designed with always train.
    """
    labelled, unlabelled = [], []
    for line in (folder / "challenge" / "done.txt").read_text().splitlines():
        item, name = line.split("\t")
        (labelled if item.startswith("training/") else unlabelled).append(name)
    design = set(files("eegproof").joinpath("design_nights.txt").read_text().split())
    free = sorted(set(labelled) - design)
    order = [free[i] for i in np.random.default_rng(2018).permutation(len(free))]
    return dict(
        test=sorted(order[:test]),
        check=sorted(order[test : test + check]),
        train=sorted(set(labelled) - set(order[: test + check])),
        unlabelled=sorted(set(unlabelled)),
    )


def one_opinion(y: np.ndarray) -> np.ndarray:
    """One label per epoch.

    Where several experts scored: the most frequent one; a tie goes to the expert who agrees most with the others that
    night.
    """
    if y.ndim == 1:
        return y
    votes = np.stack([(y == k).sum(0) for k in range(5)])  # (answers, epochs)
    agree = [
        np.mean([(a == b)[(a >= 0) & (b >= 0)].mean() for j, b in enumerate(y) if j != i]) for i, a in enumerate(y)
    ]
    out = np.where(votes.max(0) > 0, votes.argmax(0), -1)
    tied = (votes == votes.max(0)).sum(0) > 1
    for i in np.argsort(agree):  # the best expert last, so that this opinion stays
        use = tied & (y[i] >= 0) & (np.take_along_axis(votes, np.maximum(y[i], 0)[None], 0)[0] == votes.max(0))
        out[use] = y[i][use]
    return out.astype(np.int8)


def sheets(
    folder: Path, source: str, names_: list[str], kind: str = "sheets"
) -> tuple[list[dict], list[np.ndarray], list[str]]:
    """Stored sheets, labels and persons."""
    out, y, person = [], [], []
    for n in names_:
        with np.load(folder / source / kind / f"{n}.npz") as z:
            out.append({k: z[k] for k in z.files if k not in ("y", "person")})
            y.append(z["y"])
            person.append(str(z["person"]))
    return out, y, person


def ahead(items: Iterable, load: Callable, threads: int = 4, most: int = 8) -> Iterator:
    """Loads the next items in helper threads while the GPU works on the current one."""
    with ThreadPoolExecutor(threads) as helpers:
        waiting: deque = deque()
        for i in items:
            waiting.append(helpers.submit(load, i))
            if len(waiting) >= most:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def use_card(card: str, file: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Runs in a worker process, for one stored sheet: points of every answer, the guaranteed lead, the readings, and
    what is usual in the night.
    """
    c = Card.load(card)
    with np.load(file) as z:
        night = {k: z[k] for k in z.files if k not in ("y", "person")}
    v = sheet.values(night, c.lines)
    return c.totals(v).astype(np.int32), c.lead(v), v, sheet.nightly(night, c.known.night)
