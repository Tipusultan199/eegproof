# EEGProof

[![tests](https://github.com/Tipusultan199/eegproof/actions/workflows/ci.yml/badge.svg)](https://github.com/Tipusultan199/eegproof/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**Sleep stages from EEG, with a proof you can check.**

A network that reads a night of sleep gives an answer for every 30 seconds, and nobody can check why. EEGProof gives an answer *and* its proof: what was measured in microvolts and hertz, and how many points each reading gives. A small checker without any model in it measures again and adds again. It also works out the worst case: could the answer change if every reading were 1% off and the amplifier 20% off? If yes, or if the recording is unlike those the method knows, it says **not proven**, and a person should look.

> **Status: the main run has not finished yet.** The method, the tests and the [analysis plan](docs/ANALYSIS_PLAN.md) are complete. Results will appear here, whatever they are.

## Why this problem

Foundation models for EEG are getting good quickly. In October 2026 Microsoft Research published [BrainCodes](https://microsoft.github.io/BrainCodes/), a small one with open weights. In a [position paper](https://proceedings.mlr.press/v306/wang26lz.html) at ICML 2026, researchers asked for the missing half: a decision about a physiological signal should only count if somebody else can rebuild it from the evidence, step by step. The paper describes the idea and gives no system. This project builds one, for sleep, and measures what it costs.

## How it works

```
recording ──► ruler ──► sheet ──► points card ──► answer ──► checker ──► verdict
              µV, Hz    100       whole numbers              measures and
                        readings  to add up                  adds again

verdict:   proven
           not proven   a small error could change the answer, or the recording is unusual
           rejected     a reading is wrong, or the answer does not follow from the readings
```

1. **The ruler** measures two seconds at a time: how high are the slow waves, how strong is the strongest spindle, how calm is the chin? It is plain NumPy, and nothing in it is learned.
2. **The points card** gives whole-number points for each reading. It is learned from labelled nights and is a file of a few kilobytes that a person can read.
3. **The checker** measures again, adds again, and works out the smallest lead that the answer can have if the readings are not exact. A lead above zero is a guarantee, with a [short proof on paper](docs/METHODS.md#5-the-checker-and-why-the-guarantee-holds). Then it asks whether the recording is of a kind that the card knows.
4. **The reader** is a transformer with 5 million weights that first learned from recordings without labels, and then from the experts. It teaches the card and gives a second opinion. An answer of the reader counts as proven when the card proves the same one.

*Proven* does not mean *right*. It means that the answer follows from the measurements and that small errors cannot change it. How often proven answers are right is one of the questions of the study.

## The study

Everything about sleep is learned from nights of one hospital in Boston. It is tested on new people from there and on other sets of recordings from Europe and the USA:

| Question | How it is answered |
|---|---|
| How good are the answers? | 8 tests with 517 people; in the 6 tests whose electrodes BrainCodes can read, against BrainCodes, frozen and trained further |
| What is a proof worth? | how often are proven answers right, and do five experts agree more often there? |
| Does the guarantee hold? | an attacker who knows the card tries to change guaranteed answers; forged sheets; nine kinds of damaged recordings |
| Does the proof point at the right place? | spindles that two experts marked by hand |
| Does the ruler help with other questions? | brain damage in newborns, mental arithmetic |

The questions and the statistics were [fixed before the run](docs/ANALYSIS_PLAN.md).

## Try it

The whole study in small, on made-up signals, without downloading any dataset (about five minutes):

```bash
git clone https://github.com/Tipusultan199/eegproof
cd eegproof
pip install -e .
eegproof try
```

It ends with tables and a demo page in which the ruler, the card and the checker run in the browser.

The real study needs one GPU and about 130 GB of disk space: [docs/HPC.md](docs/HPC.md).

## Data

All datasets are open and are fetched by the program from their original places. None of them is part of this repository.

| Dataset | License |
|---|---|
| [PhysioNet/CinC Challenge 2018](https://physionet.org/content/challenge-2018/1.0.0/) (Boston) | ODC-BY 1.0 |
| [HMC Sleep Staging Database](https://physionet.org/content/hmc-sleep-staging/1.1/) (The Hague) | CC BY 4.0 |
| [BOAS](https://openneuro.org/datasets/ds005555) (Zaragoza) | CC0 |
| [Dreem Open Datasets](https://zenodo.org/records/15900394) (France and USA) | MIT |
| [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) (Leiden) | ODC-BY 1.0 |
| [prefSLEEP-8](https://zenodo.org/records/22975566) (at home) | CC BY 4.0 |
| [Neonatal EEG](https://zenodo.org/records/7477575) (Cork) | CC BY 4.0 |
| [EEGMAT](https://physionet.org/content/eegmat/1.0.0/) (Kyiv) | ODC-BY 1.0 |

## More

- [docs/METHODS.md](docs/METHODS.md): exactly what the program does, the proof of the guarantee, and the limits
- [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md): questions and statistics
- [docs/HPC.md](docs/HPC.md): running it on a cluster

This is research software and not a medical device. The code is under the [MIT license](LICENSE). It is my own project and is not connected to Microsoft or to the makers of the datasets.
