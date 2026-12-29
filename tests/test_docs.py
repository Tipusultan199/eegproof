"""What the documents say must be what the program does."""

import re
from pathlib import Path

import pytest
import yaml

from eegproof import card, checker, cli, ruler, sheet, tamper
from eegproof.config import Config
from eegproof.reader import Size
from eegproof.study import KINDS, TESTS

ROOT = Path(__file__).parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
read = lambda name: (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("file", DOCS, ids=lambda p: p.name)
def test_links(file):
    text = file.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if link.startswith("http"):
            continue
        path, _, part = link.partition("#")
        target = (file.parent / path).resolve() if path else file
        assert target.exists(), link
        if part:
            heads = {
                re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-")
                for h in re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
            }
            assert part in heads, link


def test_main_settings_are_the_defaults():
    main, usual = Config.load(ROOT / "configs" / "main.yaml").dump(), Config().dump()
    assert Size(**main.pop("size")) == Size(**usual.pop("size"))
    assert main == usual


def test_quick_settings_can_be_read():
    c = Config.load(ROOT / "configs" / "quick.yaml")
    assert c.name == "quick" and c.few and sum(c.challenge) < 30
    assert set(yaml.safe_load(read("configs/quick.yaml"))) <= set(c.dump())


def test_the_numbers_of_the_methods_page():
    text = read("docs/METHODS.md")
    for v in (
        checker.PROVEN,
        checker.OPEN,
        checker.UNUSUAL,
        checker.FALSE_READING,
        checker.FALSE_ANSWER,
        checker.FALSE_CARD,
    ):
        assert f"`{v}`" in text
    assert (
        (checker.READING, checker.AMPLIFIER, checker.SLICE, checker.SAME) == (0.01, 0.2, 0.02, 0.005)
        and "cut into 20 slices of 0.02" in text
        and "limit: 0.5%" in text
    )
    assert (
        (card.STEPS, card.REACH, card.TOP, card.TAIL, card.PASS) == (10, 10, 20, 0.005, 0.95)
        and "between −20 and 20" in text
        and "the range that holds 99%" in text
        and "95% of their epochs" in text
    )
    assert sheet.SILENT == 0.5 and "flatter than 0.5 µV" in text
    assert Config().keep == 100 and "A card has 100 lines" in text
    assert len(ruler.BRAIN) == 21 and len(ruler.MUSCLE) == 5
    for name in (
        "height of the signal",
        "slow-wave height",
        "line length",
        "spindle height",
        "alpha height",
        "main frequency",
        "muscle tone",
        "muscle line length",
    ):
        assert name in ruler.LABEL.values() and name in text


def test_the_plan_names_every_test_and_every_disturbance():
    text = read("docs/ANALYSIS_PLAN.md")
    assert len(TESTS) == 8 and text.count("**test**") == 8
    assert {t.card for t in TESTS.values()} == {"full", "no eye", "front", "pairs", "front pair"} <= set(KINDS)
    assert len(tamper.DISTURBANCES) == 9 and "Nine disturbances" in text
    assert len(tamper.FORGERIES) == 5 and "Forged sheets of five kinds" in text


def test_every_command_in_the_documents_exists():
    known = {"run", "fetch", "report", "check", "demo", "try", "prove", "verify"}
    used = {
        w
        for f in (*DOCS, *(ROOT / "hpc").iterdir())
        for w in re.findall(r"(?:^|bin/|`)eegproof ([a-z]+)", f.read_text(encoding="utf-8"), re.M)
    }
    assert used and used <= known
    for w in known:
        with pytest.raises(SystemExit) as end:
            cli.main([w, "--help"])
        assert end.value.code == 0


def test_shell_scripts_have_unix_line_ends():
    for f in (ROOT / "hpc").iterdir():
        assert b"\r" not in f.read_bytes()
