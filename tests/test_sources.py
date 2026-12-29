"""Every dataset in its original file format, made up in small: does it arrive as microvolts at 100 Hz with the right
labels?
"""

import io
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np
import pytest

from eegproof import cli, fake, prepare, web
from eegproof.config import Config
from eegproof.edf import Edf
from eegproof.signals import PAIRS, Recording, pack, pairs, recorded, to_100hz
from eegproof.sources import SOURCES, first_mark


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    where = tmp_path_factory.mktemp("originals")
    fake.everything(where, few=2, epochs=30, labelled=2, unlabelled=1)
    return where


def read(root, name, most=None):
    s = SOURCES[name](str(root / name / ("prefSLEEP-8.zip" if name == "prefsleep" else "")))
    return [r for item in s.items()[:most] for r in s.read(item)]


CHANNELS = {
    "challenge": [("F3", "F4", "C3", "C4", "O1", "O2", "E1", "chin")],
    "hmc": [("F4", "C3", "C4", "O2", "E1", "chin")],
    "boas": [("F3", "F4", "C3", "C4", "O1", "O2", "chin"), ("AF7", "AF8")],
    "sleepedf": [("Fpz", "Oz")],
    "prefsleep": [("AF7",)],
    "newborn": [("F3", "F4", "C3", "C4", "O1", "O2", "T3", "T4", "Cz")],
    # healthy sleepers, sleep apnea
    "dod": [("F3", "F4", "C3", "O1", "O2", "chin"), ("F3", "F4", "C3", "C4", "O1", "O2", "chin")],
}


@pytest.mark.parametrize("name", CHANNELS)
def test_recordings(root, name):
    if name == "dod":
        pytest.importorskip("h5py")
    got = read(root, name, 4)
    assert got and {r.channels for r in got} == set(CHANNELS[name])
    for r in got:
        assert r.x.dtype == np.int16 and r.y.dtype == np.int8
        assert r.y.shape[-1] == (1 if name == "newborn" else r.x.shape[1] // 3000)
        loud = r.volts()[[c != "chin" for c in r.channels]].std()
        assert 5 < loud < 60 or name == "newborn"  # microvolts and not millivolts or steps of the converter
        assert r.y.min() >= -1 and r.y.max() <= 4 and ((r.y >= 0).any() or r.name.startswith("te"))


def test_the_stages_are_the_ones_that_were_written(root):
    """The made-up signals differ so clearly between the stages that shifted labels would show."""
    for name in ("challenge", "hmc", "boas", "sleepedf"):
        for r in read(root, name, 1):
            x = r.volts()[0]
            slow = np.array([x[e * 3000 : (e + 1) * 3000].std() for e in range(len(r.y))])
            assert slow[r.y == 3].min() > 1.3 * np.median(slow[(r.y == 0) | (r.y == 1)])


def test_marks_of_a_whole_recording_find_their_place_in_a_part_of_it(root):
    """Dreem: the experts scored more than the files hold."""
    pytest.importorskip("h5py")
    s = SOURCES["dod"](str(root / "dod"))
    for item, before in (("dodh/dodh-0", 0), ("dodo/dodo-0", 9)):
        assert [len(m) for m in s._experts[item]] == [before + 30 + 4] * 5
        (r,) = s.read(item)
        assert r.y.tolist() == [m[before : before + 30] for m in s._experts[item]]
        y, x = prepare.one_opinion(r.y), r.volts()[0]
        slow = np.array([x[e * 3000 : (e + 1) * 3000].std() for e in range(len(y))])
        assert np.median(slow[y == 3]) > 1.3 * np.median(slow[(y == 0) | (y == 1)])


def test_marks_that_do_not_belong_to_the_recording_are_refused():
    rng = np.random.default_rng(5)
    whole = np.repeat(rng.integers(0, 5, 200), rng.integers(1, 12, 200))
    marks = np.where(rng.random((5, len(whole))) < 0.2, rng.integers(-1, 5, (5, len(whole))), whole)
    for first in (0, 1, 137, len(whole) - 600):
        assert first_mark(whole[first : first + 600], marks) == first
        assert first_mark(whole[first : first + 600], marks[:, first : first + 600]) == 0
    other = np.repeat(rng.integers(0, 5, 200), rng.integers(1, 12, 200))[:600]
    for m in (marks, marks[:, :600]):
        with pytest.raises(ValueError, match="fit nowhere"):
            first_mark(other, m)


def test_challenge_nights_without_stages(root):
    r = read(root, "challenge")
    assert [(v.y >= 0).any() for v in r] == [True, True, False]


def test_five_experts(root):
    pytest.importorskip("h5py")
    got = read(root, "dod")
    assert [r.name for r in got] == ["dodh_dodh-0", "dodo_dodo-0"]  # and not the one without marks
    assert all(r.y.shape == (5, 30) for r in got)
    for r, place in zip(got, ("O1", "F4")):  # not in the file, calculated from pairs
        assert 5 < r.volts((place,)).std() < 60


def test_spindles_marked_by_two_experts(root):
    r = read(root, "prefsleep")[0]
    assert r.extra["spindles_at"].shape == (14, 2) and r.extra["spindles_js"].shape == (7, 2)
    np.testing.assert_allclose(np.diff(r.extra["spindles_at"], axis=1), 1, atol=0.01)  # one second long
    assert np.diff(r.extra["pieces"])[0, 0] == pytest.approx(180, abs=0.01)


def test_people_with_two_nights_stay_together(root):
    assert len({r.person for r in read(root, "sleepedf")}) == 1
    assert len({r.person for r in read(root, "newborn")}) == 8


# ---- tools ----
def test_edf_units_and_notes():
    x = np.arange(-500, 500, dtype=np.float32) / 5
    for unit, factor in (("uV", 1), ("mV", 1e3), ("V", 1e6)):
        e = Edf(fake.edf({"A": (x, 100)}, unit=unit))
        np.testing.assert_allclose(e.signal("A"), x * factor, rtol=1e-3, atol=0.06 * factor)
        assert e.rate("A") == 100
    notes = [(0.0, 60.0, "Sleep stage W"), (60.0, 30.0, "Sleep stage 2"), (90.0, 900.0, "Sleep stage R")]
    assert Edf(fake.edf({}, notes)).notes() == notes
    short = fake.edf({"A": (x, 100)})[:-300]  # a file that was cut off
    assert len(Edf(short).signal("A")) == 800


@pytest.mark.parametrize("rate", [100, 128, 200, 250, 256, 500, 512])
def test_resampling_keeps_what_matters(rate):
    t = np.arange(20 * rate) / rate
    keep, stop = np.sin(2 * np.pi * 13 * t), np.sin(2 * np.pi * 60 * t) if rate > 120 else np.zeros(len(t))
    x = to_100hz(keep + stop, rate)
    assert len(x) == 2000
    np.testing.assert_allclose(x[200:-200], np.sin(2 * np.pi * 13 * np.arange(2000) / 100)[200:-200], atol=0.01)


def test_storage(tmp_path):
    x = np.array([[0.04, -3.26, 9000, -9000] * 2000])
    assert pack(x)[0, :4].tolist() == [0, -33, 32767, -32767]
    r = Recording(
        "n",
        "p",
        ("F3", "C3", "F4", "C4", "O1", "O2"),
        np.arange(6 * 6000, dtype=np.int16).reshape(6, -1),
        np.zeros(2, np.int8),
        {"more": np.ones(3)},
    )
    r.save(tmp_path)
    again = Recording.load(tmp_path / "n.npz")
    assert (again.name, again.person, again.channels) == ("n", "p", r.channels)
    np.testing.assert_array_equal(again.x, r.x)
    np.testing.assert_array_equal(again.extra["more"], np.ones(3))
    two = pairs(r)
    assert two.channels == tuple(PAIRS)
    np.testing.assert_array_equal(two.x[0], r.x[0].astype(int) - r.x[1])


def test_dead_channels():
    rng = np.random.default_rng(0)
    x = pack(rng.normal(0, 10, (3, 60000)))
    x[1] = 7
    r = Recording("n", "p", ("F3", "F4", "C3"), x, np.zeros(20, np.int8))
    assert recorded(r) == ("F3", "C3")
    r.x[:] = 0
    assert recorded(r) == r.channels


def test_one_file_out_of_an_archive_on_a_server(tmp_path):
    rng, raw = np.random.default_rng(0), {}
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for name, how in (
            ("one.bin", zipfile.ZIP_DEFLATED),
            ("two.bin", zipfile.ZIP_STORED),
            ("empty/", zipfile.ZIP_STORED),
        ):
            raw[name] = b"" if name == "empty/" else rng.integers(0, 9, 300_000, np.uint8).tobytes()
            z.writestr(name, raw[name], how)
    url = str(tmp_path / "a.zip")
    found = web.members(url)
    assert set(found) == {"one.bin", "two.bin"}
    for name, info in found.items():
        assert web.member(url, info, 3, piece=50_000) == raw[name]
    broken = bytearray((tmp_path / "a.zip").read_bytes())
    broken[found["two.bin"].header_offset + 200] ^= 1
    (tmp_path / "b.zip").write_bytes(broken)
    with pytest.raises(OSError, match="damaged"):
        web.member(str(tmp_path / "b.zip"), found["two.bin"])
    assert io.BytesIO(web.fetch(url, 10, 20)).read() == (tmp_path / "a.zip").read_bytes()[10:30]


def test_an_unreliable_server(tmp_path, monkeypatch):
    """The first answers break off, or the server is busy; the bytes arrive anyway."""
    raw, trouble, waited = np.random.default_rng(0).integers(0, 256, 5000, np.uint8).tobytes(), [], []

    class Answer(BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = (
                (int(v) for v in self.headers["Range"][6:].split("-")) if "Range" in self.headers else (0, len(raw) - 1)
            )
            what = trouble.pop(0) if trouble else "fine"
            if what == "busy":
                self.send_response(429)
                self.send_header("Retry-After", "7")
                self.end_headers()
                return
            self.send_response(404 if what == "gone" else 206)
            self.send_header("Content-Length", str(b + 1 - a))
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(raw)}")
            self.end_headers()
            self.wfile.write(raw[a : b + 1] if what == "fine" else raw[a : (a + b) // 2])

        def log_message(self, *_):
            pass

    monkeypatch.setattr(web.time, "sleep", waited.append)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/file"
    try:
        trouble += ["breaks off", "busy", "breaks off"]
        assert web.fetch(url, 100, 900) == raw[100:1000]
        assert waited == [1, 7, 4]
        trouble += ["busy"]
        assert web._Remote(url).size == len(raw)
        assert web.fetch(url) == raw
        trouble += ["gone"]
        with pytest.raises(OSError, match="404"):
            web.fetch(url)
        trouble += ["breaks off"] * 2
        with pytest.raises(OSError, match="IncompleteRead"):
            web.fetch(url, tries=2)
    finally:
        server.shutdown()


def test_the_split_keeps_design_nights_out_of_the_tests(tmp_path):
    from importlib.resources import files

    design = files("eegproof").joinpath("design_nights.txt").read_text().split()
    assert len(design) == len(set(design)) == 90
    names = design + [f"tr99-{i:04d}" for i in range(300)]
    (tmp_path / "challenge").mkdir()
    (tmp_path / "challenge" / "done.txt").write_text("".join(f"training/{n}\t{n}\n" for n in names) + "test/te1\tte1\n")
    s = prepare.split(tmp_path, 100, 100)
    assert [len(s[k]) for k in ("test", "check", "train", "unlabelled")] == [100, 100, 190, 1]
    assert len({*s["test"], *s["check"], *s["train"]}) == 390
    assert set(design) <= set(s["train"])
    assert prepare.split(tmp_path, 100, 100) == s


def test_a_stopped_download_goes_on(root, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(prepare, "pool", lambda *a: Here())
    prepare.fetch("hmc", tmp_path, str(root / "hmc"), some=lambda items: items[:1])
    assert prepare.names(tmp_path, "hmc") == ["SN001"]
    (tmp_path / "hmc" / "complete.txt").unlink()  # as if it had been stopped after the first one
    assert prepare.names(tmp_path, "hmc") == []
    prepare.fetch("hmc", tmp_path, str(root / "hmc"))
    assert "2 recordings, 1 to fetch" in capsys.readouterr().out
    assert prepare.names(tmp_path, "hmc") == ["SN001", "SN002"]
    tables, labels, people = prepare.sheets(tmp_path, "hmc", ["SN001", "SN002"])
    assert set(tables[0]) == {"front", "middle", "back", "eye", "chin", "eyes and front"}
    assert len(labels[0]) == 30 and people == ["SN001", "SN002"]


@pytest.mark.parametrize("broken", [2, 3])
def test_a_few_unreadable_files_do_not_stop_the_study(tmp_path, monkeypatch, broken):
    class Some:
        def __init__(self, root):
            pass

        def items(self):
            return [f"n{i:02d}" for i in range(50)]

        def read(self, item):
            if int(item[1:]) < broken:
                raise KeyError("EMG")
            return one_second(item)

    monkeypatch.setitem(prepare.SOURCES, "some", Some)
    monkeypatch.setattr(prepare, "pool", lambda *a: Here())
    monkeypatch.setattr(prepare, "_open", {})
    if broken > 50 // 25:
        with pytest.raises(SystemExit, match="3 recordings of some could not be read"):
            prepare.fetch("some", tmp_path)
        assert prepare.names(tmp_path, "some") == []
    else:
        prepare.fetch("some", tmp_path)
        assert len(prepare.names(tmp_path, "some")) == 48
        assert (tmp_path / "some" / "left_out.txt").read_text().splitlines() == [
            "n00: KeyError 'EMG'",
            "n01: KeyError 'EMG'",
        ]


def one_second(item):
    return [Recording(item, item, ("Cz",), np.zeros((1, 3000), np.int16), np.zeros(1, np.int8))]


@pytest.fixture
def shaky(monkeypatch):
    """Two sources on a server that does not always answer. ``left`` counts how often each of them still fails."""
    left, asked = {"some": 0, "other": 0}, []

    def source(name):
        class Source:
            def __init__(self, root):
                pass

            def items(self):
                asked.append(name)
                if left[name] > 0:
                    left[name] -= 1
                    raise OSError("503 Service Unavailable")
                return [f"{name}{i:03d}" for i in range(100)]

            def read(self, item):
                if left[name] < 0:  # the list arrives, but no recording
                    raise OSError("timed out")
                return one_second(item)

        return Source

    for name in left:
        monkeypatch.setitem(prepare.SOURCES, name, source(name))
    monkeypatch.setattr(prepare, "pool", lambda *a: Here())
    monkeypatch.setattr(prepare, "_open", {})
    monkeypatch.setattr(cli, "PAUSES", (0, 0))
    return left, asked


def test_a_server_that_comes_back(shaky, tmp_path, capsys):
    left, asked = shaky
    left["some"] = 2
    cli._fetch(Config(), tmp_path, ["some", "other"])
    assert asked == ["some", "some", "some", "other"]
    assert len(prepare.names(tmp_path, "some")) == len(prepare.names(tmp_path, "other")) == 100
    assert capsys.readouterr().out.count("the next attempt") == 2


def test_a_server_that_stays_down(shaky, tmp_path):
    left, asked = shaky
    left["some"] = -1
    with pytest.raises(prepare.NotNow, match="Many recordings of some could not be fetched"):
        prepare.fetch("some", tmp_path)
    assert Here.stopped == [True]  # the other recordings were not tried any more
    asked.clear()
    with pytest.raises(SystemExit, match="Run the same command again later"):
        cli._fetch(Config(), tmp_path, ["some", "other"])
    assert asked == ["some", "some", "some", "other"]  # the other source arrived all the same
    assert prepare.names(tmp_path, "some") == [] and len(prepare.names(tmp_path, "other")) == 100


def test_a_recording_counts_once(tmp_path):
    """Two runs that fetched the same source at the same time would both note what they have."""
    for source in ("hmc", "challenge"):
        (tmp_path / source).mkdir()
        (tmp_path / source / "complete.txt").touch()
    (tmp_path / "hmc" / "done.txt").write_text("SN1\tSN1\nSN2\tSN2\nSN1\tSN1\n")
    (tmp_path / "challenge" / "done.txt").write_text(
        "test/te1\tte1\ntest/te1\tte1\ntraining/tr1\ttr1\ntraining/tr1\ttr1\n"
    )
    assert prepare.names(tmp_path, "hmc") == ["SN1", "SN2"]
    assert prepare.split(tmp_path, 0, 0) == dict(test=[], check=[], train=["tr1"], unlabelled=["te1"])


def test_the_check_asks_only_servers_that_are_needed(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    down: set[str] = set()

    def fetch(url, *_, **__):
        if any(d in url for d in down):
            raise OSError("no answer")
        return b"x"

    def said():
        with pytest.raises(SystemExit):
            cli.main(["check"])
        return [r.strip() for r in capsys.readouterr().out.splitlines()]

    monkeypatch.setattr(web, "fetch", fetch)
    assert {f"ok  {n} answers" for n in ("PhysioNet", "OpenNeuro", "Zenodo", "GitHub")} <= set(said())
    down |= {"zenodo"}
    rows = said()
    assert any(r.startswith("--  Zenodo does not answer right now") for r in rows) and not any(
        "no server answers" in r for r in rows
    )
    down |= {"amazonaws", "github"}
    assert any(r.startswith("NO  no server answers") for r in said())
    for s in SOURCES:
        (tmp_path / "data" / "main" / s).mkdir(parents=True)
        (tmp_path / "data" / "main" / s / "complete.txt").touch()
    weights = tmp_path / "data" / "main" / "braincodes" / "BioCodec-release" / "biocodec_ckpt.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    rows = said()
    assert "ok  all recordings are stored in data/main" in rows and not any("answer" in r for r in rows)


class Here:
    """Stands in for the worker processes and does the work at once."""

    stopped: list = []

    def shutdown(self, cancel_futures=False):
        Here.stopped.append(cancel_futures)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def submit(self, f, *a):
        from concurrent.futures import Future

        job = Future()
        try:
            job.set_result(f(*a))
        except Exception as e:
            job.set_exception(e)
        return job
