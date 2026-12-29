# Running the study on a GPU machine or a cluster

You need one NVIDIA GPU with about 30 GB free, 8 CPU cores, 64 GB memory, about 130 GB of disk space, and internet access. No account is needed for any dataset.

## 1. One-time setup (about 15 minutes)

```bash
bash hpc/setup_env.sh
```

This makes a Python environment in `.venv`, installs PyTorch and the other packages, and runs all tests. One of them is the whole study in small, on made-up recordings, on the GPU if there is one. At the end, `eegproof check` lists what is ready.

If `python3` is older than 3.11, load a newer one first (`module avail python`, then for example `module load python/3.12`).

## 2. The study

On a machine you are logged in to, including a JupyterLab terminal:

```bash
bash hpc/run_here.sh
```

It starts with a test: about 7 GB are fetched, every step runs with a few real recordings, and `results_quick.zip` is written. This takes about half an hour. With so few nights the numbers mean nothing. They only show that everything works on this machine. Then the full study starts by itself. (Only the test: `CONFIG=configs/quick.yaml bash hpc/run_here.sh`.)

It runs in the background, so you can close the browser tab. In a JupyterLab or Open OnDemand session, the study stops when the session's time runs out. Start a new session and run the same command again: it continues where it stopped.

If you have a second GPU machine that sees the same folder, it can take over the points cards, the learning curve, the further questions, the answers of the card and of the reader, and the attacks. This saves more than two hours. Start it there while the first machine is in stage 4:

```bash
bash hpc/second_machine.sh
```

On a SLURM cluster, from the project folder:

```bash
sbatch hpc/run.sbatch
```

If your cluster needs a partition or an account, fill in the two lines at the top of `hpc/run.sbatch`.

## 3. Follow it

```bash
tail -f logs/main-*.out
```

| Stage | What happens | Time with one L40S |
|---|---|---|
| 1/8 | fetches the recordings (about 350 GB, of which about 110 GB are kept) and reads them with the ruler; three more datasets (60 GB) come from Zenodo, a slower server, in the background until stage 6 | depends on the connection: 1 to 2 hours at 100 MB/s |
| 2/8 | the reader learns to fill in hidden pieces | 2.5 hours |
| 3/8 | the reader learns sleep stages, three times | up to 1.5 hours |
| 4/8 | BrainCodes, frozen and trained further twice | up to 2.5 hours |
| 5/8 | the points cards | about 20 minutes |
| 6/8 | all systems on all tests | about 30 minutes |
| 7/8 | attacks, spindles, newborns, mental arithmetic, speed, learning curve | about 2 hours |
| 8/8 | statistics, figures, tables | a few minutes |

These are estimates from before the first full run.

## 4. Results

The run ends by writing `results_main.zip` in the project folder: `RESULTS.md`, figures, the points cards, the trained reader, and the logs. It holds no recordings, except an excerpt of about 40 minutes of one person for the demo page.

## If something goes wrong

| What you see | What to do |
|---|---|
| `This session ... has no GPU` | Start a new session with 1 GPU. Everything that was fetched is kept. |
| `PyTorch ... cannot use this machine's GPU` | The GPU driver is older than PyTorch expects: `TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh` |
| `... could not be fetched` and `the next attempt is in ...` | Nothing: a server did not answer, and the program tries again by itself. If it gives up after four attempts, run the same command again later. It fetches only what is missing. |
| `not complete and left out: dod` | Zenodo did not answer. Everything else is there. Run the same command again later: it adds what is missing. |
| `CUDA out of memory` | Another program uses the GPU, or it is smaller. Wait until the GPU is free, or write smaller numbers for `gigabytes`, `pretrain_batch` and `teach_batch` in the settings file. |
| `stopped with an error ..., attempt 1 of 3` | Nothing: the study starts again by itself, up to two times, and goes on where it was. |
| The run stopped for any other reason | Open an issue with the last 40 lines: `tail -n 40 logs/main-*.out` |

To write the tables, figures and the ZIP again from the finished work (a few minutes): `.venv/bin/eegproof report`

Starting again never repeats finished work. If the settings or the code of the study changed, the earlier results folder is renamed and kept.
