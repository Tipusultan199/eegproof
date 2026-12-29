#!/usr/bin/env bash
# EEGProof on a second machine, while the study runs on the first one.
#
#   In a terminal of the second machine, which must see the same folder:   bash hpc/second_machine.sh
#   This file also works from the folder that holds the folder "eegproof".
#
# The first machine trains BrainCodes for about two hours. In the meantime this one does the parts of the study that do not need it: the points
# cards, how many labelled nights are needed, the further questions, and the answers of the card and of the reader on all tests. Then it does the
# attacks, which need only the first trained copy of BrainCodes. The first machine finds all of this finished and goes on with what is left.
# The program and its settings are not changed. If this machine stops, the first one simply does these parts itself.
{
set -euo pipefail
cd "$(dirname "$0")"
if [ -x eegproof/.venv/bin/python ]; then cd eegproof; elif [ -x ../.venv/bin/python ]; then cd ..; fi
if [ ! -x .venv/bin/python ]; then echo "There is no installed EEGProof here. Put this file next to the folder eegproof."; exit 1; fi
unset PYTHONPATH
CONFIG=configs/main.yaml DATA=data/main OUT=results/main
FIRST=$(ls -t logs/main-*.out 2> /dev/null | sed -n 1p || true)
if [ -z "$FIRST" ]; then echo "The study was not started yet. Start it first:  bash $PWD/hpc/run_here.sh"; exit 1; fi
if grep -q "^finished at" "$FIRST"; then echo "The study is already finished: $PWD/results_main.zip"; exit; fi
if grep -q "attempt 3 of 3" "$FIRST"; then tail -n 30 "$FIRST"; echo "The study has stopped on the first machine. Please send me these lines."; exit 1; fi
if grep -q "^== [78]/8" "$FIRST"; then echo "The first machine is nearly finished. A second one would not save time any more, so nothing was started."; exit; fi
EARLIER=
for f in logs/second-*.pid; do
    [ -f "$f" ] || continue
    read -r PID WHERE WHAT < "$f" || true
    if [ "$WHERE" = "$(hostname)" ]; then
        if ! kill -0 "$PID" 2> /dev/null; then continue; fi
        if [ "$WHAT" = second ]; then EARLIER=$PID; continue; fi  # an earlier version of this file, which does fewer parts: wait for its end
    elif grep -q "has done its part\|Error" "${f%.pid}.out" || [ -z "$(find "${f%.pid}.out" -mmin -60)" ]; then continue; fi
    if [ "$WHERE" != "$(hostname)" ] && [ "$WHAT" = second ]; then echo "The second part runs on $WHERE. Please start this file there."; exit 1; fi
    echo "This already runs on $WHERE. Look at it:  tail -n 20 $PWD/${f%.pid}.out"; exit 1
done
FREE=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2> /dev/null | grep '^[0-9]' | sort -t, -k2 -nr | sed -n 1p || true)
if [ -z "$FREE" ]; then echo "This session on $(hostname) has no GPU."; exit 1; fi
WHERE="another machine"
if [ -f "${FIRST%.out}.pid" ]; then read -r PID WHERE _ < "${FIRST%.out}.pid" || true; fi
if [ "$WHERE" = "$(hostname)" ] && [ "${FREE#*, }" -lt 44000 ]; then
    echo "This is $WHERE, where the study already runs. Please start this file in the other JupyterLab session."; exit 1
fi
if [ -z "$EARLIER" ] && [ "${FREE#*, }" -lt 30000 ]; then
    echo "The GPU of $(hostname) has only $((${FREE#*, } / 1000)) GB of free memory, about 30 are needed. Nothing was started. The first machine goes on alone."; exit 1
fi
if ! .venv/bin/python -c "import eegproof" 2> /dev/null; then echo "The setup does not work on $(hostname). Nothing was started. The first machine goes on alone."; exit 1; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${FREE%%,*}}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1  # as on the first machine
LOG=logs/second-$(hostname | cut -d. -f1)-$(date +%m%d-%H%M%S)
cat > "$LOG.py" << 'PROGRAM'
"""The parts of the study that do not need BrainCodes after its training, on a second machine that sees the same folder.
usage: python second.py SETTINGS RECORDINGS RESULTS LOG_OF_THE_FIRST_MACHINE"""

import json
import sys
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from eegproof import braincodes, cli
from eegproof import reader as R
from eegproof.config import Config
from eegproof.study import HEAD, KINDS, Study, load_judge
from eegproof.training import say


def whole(real):
    """A file appears complete or not at all, because the other machine looks into the same folder."""

    def save(file, *arrays, **named):
        part = Path(file).with_name(f"part-{Path(file).name}")
        real(part, *arrays, **named)
        if Path(file).exists():
            part.unlink()  # the other machine was faster
        else:
            part.replace(file)

    return save


class Nets(dict):
    """Loads every network when it is first needed: the first machine may still be training the others."""

    def __init__(self, study: Study):
        super().__init__()
        self.study = study

    def __missing__(self, name: str):
        s, kind = self.study, name.rsplit(" ", 1)
        if name == "base":
            net = R.load(s.models / "reader.pt", s.device).eval()
        elif name == "BrainCodes frozen body":
            net = braincodes.Tuned(s.bc, HEAD).to(s.device).eval()
        elif name.endswith(", frozen"):
            net = s._load_probe({"reader, frozen": "reader", "BrainCodes, frozen": "braincodes"}[name])
        else:
            net = {"reader": lambda k: load_judge(s.models / f"judge_{k}.pt", s.device), "BrainCodes": s._load_tuned}[
                kind[0]
            ](int(kind[1]))
        self[name] = net
        return net


class Second(Study):
    @cached_property
    def _nets(self) -> dict:
        return Nets(self)

    def _systems(self, test: str) -> list[str]:
        """The answers of BrainCodes come from the first machine, which trains it."""
        return [s for s in super()._systems(test) if s.startswith("reader")]


def main(settings: str, data: Path, out: Path, first: Path) -> None:
    cfg = Config.load(settings)
    if json.loads((out / "config.json").read_text(encoding="utf-8")) != json.loads(
        json.dumps({**cfg.dump(), "code": cli.code_id()})
    ):
        raise SystemExit("Error: the results on the first machine come from another version or other settings.")
    np.save, np.savez = whole(np.save), whole(np.savez)
    torch.cuda.set_per_process_memory_fraction(0.93)
    study, note = Second(cfg, data, out, "cuda"), out / "logs" / "second_machine.json"
    spent = json.loads(note.read_text(encoding="utf-8"))["seconds"] if note.exists() else {}
    seeds, probe, trained = (
        cfg.braincodes_seeds,
        out / "logs" / "probe_braincodes.json",
        study.models / "braincodes_0.pt",
    )
    last = f"BrainCodes learns sleep stages from {len(study.split['train'])} nights ({seeds} of {seeds})"

    def there(text: str) -> bool:
        return text in first.read_text(encoding="utf-8", errors="replace")

    def until(ready, what: str) -> None:
        if not ready():
            say(f"waiting for {what} from the first machine")
        while not ready():
            if there("attempt 3 of 3"):
                raise SystemExit("Error: the first machine has stopped.")
            time.sleep(20)

    def do(name: str, title: str) -> None:
        cli._stage(title)
        t = time.time()
        getattr(study, name)()
        spent[name] = spent.get(name, 0) + round(time.time() - t)
        study.note("logs/second_machine.json", dict(GPU=torch.cuda.get_device_name(0), seconds=spent))
        say(f"done in {(time.time() - t) / 60:.0f} minutes")
        torch.cuda.empty_cache()

    if not all((out / "cards" / f"{k}.json").exists() for k in KINDS):
        if there(last):  # the first machine will need the cards soon: it makes them itself
            until(lambda: there("== 6/8"), "the points cards")
        else:
            do("cards", "the points cards")
    if not (study.raw / "curve.npz").exists():
        until(probe.exists, "the description of all nights by BrainCodes")
        time.sleep(30)  # until the last files are visible here too
        do("curve", "how many labelled nights are needed?")
    if not there("== 7/8 spindles"):
        do("more", "spindles, newborns, mental arithmetic, speed")
    if not there("== 6/8"):
        do("answers", "the points card and the reader on all tests")
    until(trained.exists, "the first trained BrainCodes")
    time.sleep(30)
    if not there("== 7/8"):
        do("attacks", "attacks on the proofs")
    say("the second machine has done its part")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
PROGRAM
START=(nohup); if command -v setsid > /dev/null; then START=(setsid nohup); fi
FOLLOW='if [ -n "$1" ]; then echo "waiting for the end of the program that already runs on this machine"; while kill -0 "$1" 2> /dev/null; do sleep 20; done; fi; shift; exec "$@"'
"${START[@]}" bash -c "$FOLLOW" second "$EARLIER" .venv/bin/python "$LOG.py" "$CONFIG" "$DATA" "$OUT" "$FIRST" > "$LOG.out" 2>&1 < /dev/null &
PID=$!
echo "$PID $(hostname) second-machine" > "$LOG.pid"
echo "Started on $(hostname). Waiting for its first lines ..."
for i in $(seq 60); do
    sleep "${WAIT:-5}"
    if ! kill -0 $PID 2> /dev/null && ! grep -q "has done its part" "$LOG.out"; then
        tail -n 30 "$LOG.out"; echo "The second part has stopped. Please send me these lines. The first machine is not affected."; exit 1
    fi
    if grep -q "card '\|waiting for\|done in" "$LOG.out" || [ "$(ls $OUT/raw/shares 2> /dev/null | wc -l)" -gt 20 ]; then break; fi
done
tail -n 5 "$LOG.out"
echo "It works. You can close this tab: both machines go on by themselves."
echo "Look at it later:  tail -n 20 $PWD/$LOG.out"
exit
}
