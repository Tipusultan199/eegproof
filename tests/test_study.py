"""The whole study in small, on made-up recordings (some minutes).

Its numbers mean nothing; what counts is that every step works.
"""

import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from eegproof import cli, fake
from eegproof.config import Config
from eegproof.study import Study


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    where, before = tmp_path_factory.mktemp("study"), os.getcwd()
    os.chdir(where)
    try:
        fake.tour(where)
        yield where
    finally:
        os.chdir(before)


def test_every_step_left_its_results(place):
    out = place / "results"
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    for part in (
        "## 1. How good",
        "## 2. What is a proof worth",
        "## 3. Does the guarantee hold",
        "## 4. Does the proof point",
        "## 5. The same ruler",
        "## 6. How many labelled nights",
        "## 7. Speed",
    ):
        assert part in text
    assert "nan" not in text.lower().split() and "None" not in text
    for name in ("accuracy", "proven", "disturbed", "nights", "more", "example"):
        assert (out / "figures" / f"{name}.png").stat().st_size > 10_000
    assert len(list((out / "cards").glob("*.json"))) == 11  # nine for sleep, one for newborns, and how they were chosen
    assert set(json.loads((out / "seconds.json").read_text())) == set(cli.STAGES) - {"fetch", "report"}


def test_no_guaranteed_answer_was_changed(place):
    rows = json.loads((place / "results" / "raw" / "within.json").read_text())
    assert sum(r["proven"] for r in rows) > 0
    assert sum(r["proven_changed"] for r in rows) == 0
    forged = json.loads((place / "results" / "raw" / "forged.json").read_text())
    assert all(r["honest sheets"][0] == 0 for r in forged)
    assert all(r[k][0] == r[k][1] for r in forged for k in ("another answer", "another card"))


def test_labels_that_start_at_another_time_are_noticed(place):
    from sklearn.metrics import cohen_kappa_score

    from eegproof.evaluate import Evaluation, best_start

    e = Evaluation(place / "data", place / "results")
    assert {k: v["recordings"] for k, v in e.moved().items()} == {k: len(t["names"]) for k, t in e.tests.items()}
    # answers that are mostly right, and labels that start 6 epochs too early or 6 too late
    y = np.repeat([0, 1, 2, 3, 2, 4, 2, 3, 2, 4, 0], [7, 2, 9, 8, 5, 6, 11, 4, 9, 9, 5]).astype(np.int8)
    good = np.where(np.arange(len(y)) % 8 == 3, (y + 1) % 5, y)
    epochs, there, here = best_start(good, y)
    assert epochs == 0 and there == here == pytest.approx(cohen_kappa_score(good, y))
    epochs, there, here = best_start(good, np.where(np.arange(len(y)) < 20, -1, np.roll(y, 6)))
    assert epochs == 6 and there > 0.75 and here < 0.2
    points = lambda v: 2.0 * np.eye(5)[v]
    e.tests = {"boston": dict(names=["a", "b", "c", "d"], y=[y, np.roll(y, 6), np.roll(y, -6), y])}
    e.answers = lambda system, test: [[points(good)] * 3 + [points(np.full(len(y), 2))]]
    got = e.moved()["boston"]
    assert got["recordings"] == 4 and {k: v["epochs"] for k, v in got["better_elsewhere"].items()} == {"b": 6, "c": -6}
    text = (place / "results" / "RESULTS.md").read_text(encoding="utf-8")
    assert "Do the labels start at the same time as the recordings?" in text


def test_nobody_is_in_two_parts(place):
    from eegproof import prepare

    s = prepare.split(place / "data", 2, 2)
    assert len({n for part in s.values() for n in part}) == sum(map(len, s.values())) == 16


def test_a_second_run_repeats_nothing(place):
    raw = lambda: {p: p.stat().st_mtime_ns for p in (place / "results" / "raw").rglob("*") if p.is_file()}
    before = raw()
    cli.main(
        [
            "run",
            "-c",
            str(place / "try.yaml"),
            "--data",
            str(place / "data"),
            "--out",
            str(place / "results"),
            "--zip",
            str(place / "results.zip"),
        ]
    )
    assert raw() == before


def test_a_missing_dataset_is_named(place):
    mark = place / "data" / "prefsleep" / "complete.txt"
    count = mark.read_text()
    mark.unlink()
    try:
        cli.main(["report", "--data", str(place / "data"), "--out", str(place / "results")])
    finally:
        mark.write_text(count)
    text = (place / "results" / "RESULTS.md").read_text(encoding="utf-8")
    assert (
        "**Not in these results**, because the recordings could not be fetched completely: prefSLEEP-8 (home"
        " recordings)." in text
    )
    assert "At home" not in text and "Leiden" in text


def test_recordings_that_arrive_later_are_added(place):
    """As if the recordings made at home had not been there in the first run."""
    raw, before = place / "results" / "raw", {}
    for name in ("within.json", "forged.json"):
        rows = before[name] = json.loads((raw / name).read_text())
        (raw / name).write_text(json.dumps([r for r in rows if r["test"] != "home"]))
        assert len(json.loads((raw / name).read_text())) < len(rows)
    gone = sorted((raw / "answers").glob("*/home.npz"))
    for f in gone:
        f.unlink()
    cli.main(
        [
            "run",
            "-c",
            str(place / "try.yaml"),
            "--data",
            str(place / "data"),
            "--out",
            str(place / "results"),
            "--zip",
            str(place / "results.zip"),
        ]
    )
    assert gone and all(f.exists() for f in gone)
    order = lambda rows: sorted(rows, key=lambda r: (r["test"], r["name"]))
    for name, rows in before.items():
        assert order(json.loads((raw / name).read_text())) == order(rows)


def test_the_zip_holds_no_recordings(place):
    with zipfile.ZipFile(place / "results.zip") as z:
        names = z.namelist()
    assert "results/RESULTS.md" in names and "results/models/reader.pt" in names and "results/cards/full.json" in names
    assert [n for n in names if n.endswith(".npz")] == ["results/demo_clip.npz"]
    assert not [n for n in names if "raw" in n or "signals" in n]


def test_the_demo_page(place):
    page = (place / "demo.html").read_text(encoding="utf-8")
    assert "/*DATA*/" not in page and "const D = {" in page and "Made-up signals" in page
    assert "http://" not in page.replace("http://www.w3.org", "")  # nothing is loaded from elsewhere


def test_proofs_for_your_own_file(place, capsys):
    rng = np.random.default_rng(5)
    x = fake.night(fake.stages(40, rng), 200, ("F4", "C4", "O2", "eye", "chin"), rng)
    file, proof = place / "own.edf", place / "own.json"
    file.write_bytes(
        fake.edf(
            {
                "F4-M1": (x["F4"], 200),
                "C4-M1": (x["C4"], 200),
                "O2-M1": (x["O2"], 200),
                "E1-M2": (x["eye"], 200),
                "EMG": (x["chin"], 200),
            }
        )
    )
    own = [
        str(file),
        "--front",
        "F4-M1",
        "--middle",
        "C4-M1",
        "--back",
        "O2-M1",
        "--eye",
        "E1-M2",
        "--chin",
        "EMG",
        "--cards",
        str(place / "results" / "cards"),
    ]
    cli.main(["prove", *own, "--proof", str(proof), "--epoch", "3"])
    said = capsys.readouterr().out
    assert "40 answers for 30 seconds each" in said and "Epoch 3:" in said and "rejected" not in said
    verify = ["verify", own[0], str(proof), *own[1:]]
    with pytest.raises(SystemExit) as end:
        cli.main(verify)
    assert end.value.code == 0
    claim = json.loads(proof.read_text())
    claim["answers"][10] = (claim["answers"][10] + 1) % 5
    proof.write_text(json.dumps(claim))
    with pytest.raises(SystemExit) as end:
        cli.main(verify)
    assert end.value.code == 1
    assert "1  rejected: the answer does not follow" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no channel 'Fz'"):
        cli.main(["prove", str(file), "--front", "Fz"])


def test_earlier_results_are_kept_when_something_changed(tmp_path):
    out = tmp_path / "main"
    cli._settle(out, Config())
    (out / "RESULTS.md").write_text("first")
    cli._settle(out, Config())
    assert (out / "RESULTS.md").exists()
    cli._settle(out, Config(keep=50))
    assert not (out / "RESULTS.md").exists()
    assert [p.read_text() for p in tmp_path.glob("main.before-*/RESULTS.md")] == ["first"]


def test_finished_work_is_kept_when_a_change_makes_the_same_numbers(tmp_path, monkeypatch):
    out = tmp_path / "main"
    cli._settle(out, Config())
    (out / "RESULTS.md").write_text("first")
    note = json.loads((out / "config.json").read_text())
    older = json.dumps(note | {"code": "older"})
    monkeypatch.setattr(cli, "SAME", {"older": note["code"]})
    (out / "config.json").write_text(older)
    cli._settle(out, Config())
    assert (out / "RESULTS.md").exists() and json.loads((out / "config.json").read_text()) == note
    (out / "config.json").write_text(older)
    cli._settle(out, Config(keep=50))  # other settings are never the same
    assert not (out / "RESULTS.md").exists()


def test_the_main_run_goes_on_with_this_version():
    """It was started with the first of these versions and finished with the second.

    If the study code changes again without a new line in SAME, everything would start from the beginning.
    """
    assert cli.SAME["f0ba4ac110"] == cli.SAME["f3086a2dc3"] == cli.code_id()
    assert "d62bdad5c5" not in cli.SAME  # recordings that were stored with the wrong Dreem labels are refused


@pytest.mark.skipif(os.name == "nt", reason="needs a shell")
@pytest.mark.parametrize(("fails", "code"), [(0, 0), (2, 0), (9, 1)])
def test_the_study_starts_again_after_an_error(tmp_path, fails, code):
    """With a program that fails so many times before it works."""
    program = tmp_path / ".venv" / "bin" / "eegproof"
    for folder in (program.parent, tmp_path / "configs"):
        folder.mkdir(parents=True)
    (tmp_path / "configs" / "main.yaml").write_text("name: main\n")
    (tmp_path / "results_quick.zip").write_text("")  # the test with a few recordings is done
    program.write_text(
        '#!/usr/bin/env bash\n[ "$1" = run ] || exit 0\necho start >> starts.txt\n[ "$(wc -l < starts.txt)" -gt'
        f" {fails} ]\n"
    )
    program.chmod(0o755)
    more = {"PAUSE": "0", "SLURM_SUBMIT_DIR": str(tmp_path)}
    r = subprocess.run(
        ["bash", str(Path(__file__).parents[1] / "hpc" / "run.sbatch")],
        env=os.environ | more,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == code, r.stdout + r.stderr
    assert len((tmp_path / "starts.txt").read_text().split()) == min(fails + 1, 3)
    assert ("finished at" in r.stdout) == (code == 0)


def test_a_second_machine_gives_the_same_answers(place):
    """The program inside of hpc/second_machine.sh does whole stages with a class that is built on Study, and loads each
    network when it is needed.
    """
    text = (Path(__file__).parents[1] / "hpc" / "second_machine.sh").read_text(encoding="utf-8")
    names = {"__name__": "second"}
    exec(compile(text.split("<< 'PROGRAM'\n")[1].split("\nPROGRAM\n")[0], "second_machine.sh", "exec"), names)
    first, second = (
        kind(Config.load(place / "try.yaml"), place / "data", place / "results", "cpu")
        for kind in (Study, names["Second"])
    )
    for name, net in first._nets.items():
        a, b = net.state_dict(), second._nets[name].state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    gone = {f: dict(np.load(f)) for f in sorted((place / "results" / "raw" / "answers").glob("*/home.npz"))}
    for f in gone:
        f.unlink()
    second.answers()
    for f, before in gone.items():
        after = dict(np.load(f))
        assert after.keys() == before.keys() and all(np.array_equal(after[k], before[k]) for k in before)


def test_recordings_of_another_version_are_refused(tmp_path, monkeypatch):
    (tmp_path / "code.txt").write_text("another")
    with pytest.raises(SystemExit, match="another version"):
        cli._fetch(Config(), tmp_path, [])
    with pytest.raises(SystemExit, match="another version"):
        cli.finish(tmp_path, tmp_path / "results")
    monkeypatch.setattr(cli, "SAME", {"another": cli.code_id(cli.DATA_CODE)})  # unless it stores the same numbers
    cli._fetch(Config(), tmp_path, [])
    assert (tmp_path / "code.txt").read_text() == cli.code_id(cli.DATA_CODE)
