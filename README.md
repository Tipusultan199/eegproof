# EEGProof

[![tests](https://github.com/Tipusultan199/eegproof/actions/workflows/ci.yml/badge.svg)](https://github.com/Tipusultan199/eegproof/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**Sleep stages from EEG, with a proof you can check.**

A network that reads a night of sleep gives an answer for every 30 seconds, and nobody can check why. EEGProof gives an answer *and* its proof: what was measured in microvolts and hertz, and how many points each reading gives. A small checker without any model in it measures again and adds again. It also works out the worst case: could the answer change if every reading were 1% off and the amplifier 20% off? If yes, or if the recording is unlike those the method knows, it says **not proven**, and a person should look.

![Agreement with the experts in eight tests](docs/results/figures/accuracy.png)

## Results

Everything about sleep was learned in one hospital in Boston and tested on 517 other people. The questions and the statistics were [fixed in a plan](docs/ANALYSIS_PLAN.md) before the run. BrainCodes is Microsoft Research's open EEG foundation model of October 2026. All numbers are in [docs/results/RESULTS.md](docs/results/RESULTS.md).

| Question | Answer |
|---|---|
| Can a card of 100 lines, which a person can read, keep up with a foundation model? | **Nearly.** The Hague: no clear difference to BrainCodes trained further (kappa 0.707 and 0.705). Boston: a little worse (0.719 and 0.734). Sleep apnea: better (0.710 and 0.680). Headband: worse (0.559 and 0.588). In all five tests with frozen BrainCodes, the card is better |
| And the reader, the network of this project? | It is better than BrainCodes in all five tests in which both can read the same brain channels, by 0.010 to 0.062. With eye and chin it reaches 0.756 in Boston and 0.745 in The Hague |
| Are proven answers right more often? | **Yes, in all eight tests**: 82% to 90% of them are right, and 55% to 75% of the others. Between 52% and 75% of the answers are proven, but only 37% in the eight nights recorded at home |
| Does the guarantee hold? | An attacker who knows the card changed **0 of 115,708** guaranteed answers, and 30,928 of 32,293 others |
| Can a proof be forged? | 148,001 honest sheets passed. A single reading changed by 2% was noticed in 7,041 of 7,051 cases. Every sheet with the readings of another epoch or person, another answer or another card was rejected |
| Does the proof point at the right place? | When a proof names a sleep spindle, an expert had marked one there in 90% of 67 epochs (a random place: 23%) |
| Is the ruler useful for other questions? | Brain damage in newborns, four grades: 66% balanced accuracy, frozen BrainCodes 44%. Mental arithmetic: no better than BrainCodes (68% and 69%) |
| What does it cost? | The card is a file of 28 kB. Eight hours of sleep, with all guarantees, take 3 seconds on one processor core. BrainCodes needs 6 minutes there |

![How often proven answers are right](docs/results/figures/proven.png)

**What did not work, and what to know:**

- **A proof is not the best way to pick the right answers.** Out of equally many answers, those of which a network is most sure are right more often than the proven ones: for the reader by 4 to 8 points in seven of eight tests, for BrainCodes by 1.5 to 3.5 points in four of six. (On sleep apnea there is no clear difference to BrainCodes, and on the headband the card is 5 points better.) But a network's confidence cannot be checked, and a proof can.
- **Damaged recordings.** In 4 of 18 cases, the answers that were still called proven were less reliable than the plan allows: an amplifier at half or double strength, and a loose contact. In these cases 9% to 20% of the answers were still called proven, instead of 62% to 69%.
- **Microvolts** helped the card in The Hague (+0.033) but not in Boston.
- **A mistake of mine.** In the first results the labels of the Dreem recordings stood at the wrong time, and every system seemed to fail there. The plan shows [what was wrong, the first numbers and the corrected ones](docs/ANALYSIS_PLAN.md#changes-after-this-date). The report now looks for such shifts in every recording.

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
4. **The reader** is a transformer with 6 million weights that first learned from recordings without labels, and then from the experts. It teaches the card and gives a second opinion. An answer of the reader counts as proven when the card proves the same one.

*Proven* does not mean *right*. It means that the answer follows from the measurements and that small errors cannot change it. How often proven answers are right is one of the questions above.

## Try it

The whole study in small, on made-up signals, without downloading any dataset (about five minutes):

```bash
git clone https://github.com/Tipusultan199/eegproof
cd eegproof
pip install -e .
eegproof try
```

It ends with tables and a demo page in which the ruler, the card and the checker run in the browser.

Your own recording (EDF), with the cards of the study. Name the channels that you have:

```bash
eegproof prove night.edf --front F3-M2 --middle C3-M2 --back O1-M2 --chin Chin1-Chin2 --proof night-proof.npz
eegproof verify night.edf night-proof.npz --front F3-M2 --middle C3-M2 --back O1-M2 --chin Chin1-Chin2
```

`--epoch 120` explains one answer in words. The real study needs one GPU and about 130 GB of disk space: [docs/HPC.md](docs/HPC.md).

## Data

All datasets are open and are fetched by the program from their original places. No recording is part of this repository. One [figure](docs/results/figures/example.png) shows 30 seconds of a night from Boston.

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
- [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md): questions and statistics, fixed before the run, and every change after it
- [docs/results/RESULTS.md](docs/results/RESULTS.md): all results
- [docs/HPC.md](docs/HPC.md): running it on a cluster

This is research software and not a medical device. The code is under the [MIT license](LICENSE). It is my own project and is not connected to Microsoft or to the makers of the datasets.
