# Analysis plan

Written on 27 December 2026, before the main run. At this time no system had been scored on any test person. Anything that changes later is listed at the end, with the reason.

## What is tested

EEGProof gives a sleep stage for every 30 seconds of a recording, and a proof for the answers that have one. Four parts work together:

- The **ruler** measures the recording in microvolts and hertz. Nothing in it is learned.
- The **points card** turns 100 of these readings into whole-number points for each stage. It is learned from labelled nights and is a file of a few kilobytes.
- The **checker** measures again, adds the points again, works out whether small measuring errors could change the answer, and asks whether the recording is of a kind that the card knows. Only an answer that passes all four steps is called *proven*.
- The **reader** is a transformer that first learned from recordings without labels. It gives a second answer, without a proof of its own.

*Proven* does not mean *correct*. It means that the answer follows from what was measured and that small errors of measurement cannot change it. How often proven answers are also right is question 2.

The comparison is Microsoft's [BrainCodes](https://arxiv.org/abs/2610.29320), an EEG foundation model published in October 2026, with its released weights.

## What was already known when this was written

- The ruler, the card and the checker were designed on 90 labelled nights from Boston, listed in [design_nights.txt](../src/eegproof/design_nights.txt). They are always part of the learning data and never of a test.
- In cross-validation over these 90 nights the card agreed with the experts with a kappa of about 0.72. On 15 of them the card reached 0.69 and frozen BrainCodes 0.60.
- The last question of the checker, about the kind of recording, was added because of a weakness on these nights: with strong noise, the guarantee alone still held for 48% of the answers, and only 38% of those were right. The rule for windows without a signal was added at the same time.
- The mental arithmetic dataset was used while the ruler was designed. Its result is therefore not an independent test.
- For all other datasets the file formats, channel names, units and label files were checked for completeness, and the general signal level was looked at in one recording per hospital and in six headband recordings. One Dreem recording has no labels from the five experts and is left out. No answer was compared with a label.

## Data

Everything is learned from the first dataset. No recording of the others is used for learning, except in question 5, where people are kept apart by cross-validation.

| Dataset | People | Recordings | Used for |
|---|---:|---:|---|
| PhysioNet/CinC Challenge 2018, Boston | 1,983 | 994 with stages, 989 without | learning (794 with stages, all without), settings (100), **test** (100) |
| HMC, The Hague | 151 | 151 | **test** |
| BOAS, Zaragoza, laboratory electrodes | 100 | 128 | **test** |
| BOAS, Zaragoza, headband, the same nights | 100 | 128 | **test** |
| Dreem, healthy sleepers, five experts | 25 | 25 | **test** |
| Dreem, sleep apnea, five experts | 55 | 55 | **test** |
| Sleep-EDF, Leiden, recorded on tape | 78 | 153 | **test** |
| prefSLEEP-8, headband at home, spindles marked by two experts | 8 | 8 | **test**, question 4 |
| Newborn EEG, Cork | 53 | 169 hours | question 5 |
| EEGMAT, Kyiv | 36 | 72 | question 5 |

The 200 nights for settings and test are drawn once with a fixed random seed from the 904 labelled nights that were not used for the design.

Each test uses the points card that fits its electrodes. This was decided from the channel names alone:

| Card | Readings from | Used for |
|---|---|---|
| full | front, middle, back, eye, chin | Boston, The Hague |
| no eye | front, middle, back, chin | Zaragoza laboratory, both Dreem sets |
| front | front | Zaragoza headband |
| pairs, without microvolts | front and back, between two electrodes on the head | Leiden |
| front pair, without microvolts | front, between two electrodes on the head | at home |

An epoch in which no electrode on the head recorded anything (all below 0.5 µV) is not scored, for any system. A file that arrives but cannot be read is left out for every system and named in the results. Where five experts scored a night, the most frequent stage counts, and a tie goes to the expert who agrees most with the others in that night.

## Systems

| System | Input | Trained copies |
|---|---|---:|
| Card | all channels of its test | 1 |
| Card without microvolts, card with brain channels only | the same with less | 1 each |
| Reader, trained further with labels | all channels | 3 |
| Reader, frozen, with a small readout | all channels | 1 |
| Reader with brain channels only | brain channels | the same 3 |
| BrainCodes, trained further with labels | brain channels, which is all it can read | 2 |
| BrainCodes, frozen, with a small readout | brain channels | 1 |

BrainCodes knows each channel by the position of one electrode. It therefore takes no part in the two tests that were recorded between two electrodes on the head (Leiden, at home). For the headband only the version that was trained further is used, because the readout of the frozen version needs all three areas of the head.

BrainCodes is trained further with the recipe of its paper. Both foundation models get the same small transformer along the night, the same readout when frozen, the same labelled nights and the same nights for settings. Settings are chosen on the 100 nights for settings only. Where a system has several copies, its score is the average of the copies.

## Questions

### 1. How good are the answers?

Measure: Cohen's kappa over all scored epochs of a test. Accuracy, average F1 and balanced accuracy are reported too.

**Main comparisons** (six tests, corrected together): the card minus BrainCodes trained further, the card minus BrainCodes frozen, and the card minus the reader, each in Boston and in The Hague. I call a system better only if the corrected p value is below 0.05. I call the card "about as good" only if the lower end of the 95% interval of the difference is above −0.03.

Two more families, each corrected within itself: the same input for both (brain channels only, card and reader against BrainCodes), and the value of microvolts (card with and without). The other six tests are reported with intervals and without correction.

### 2. What is a proof worth?

- The share of answers that are proven, and how often proven and other answers are right. A proof is worth something if the difference, proven minus other, has an interval above zero in every test.
- The same for the guarantee alone, without the last question of the checker, and after the card has seen the other half of the people of that laboratory, without labels.
- The whole system: the reader answers, and the answer counts as proven if the card proves the same one.
- For the reader and for BrainCodes: the same number of answers, those of which the network is most sure. If the networks' own confidence picks better answers, this will be said. It would not make a proof useless, because confidence cannot be checked, but it belongs in the picture.
- In the Dreem nights: do two experts agree more often where the answer is proven?

### 3. Does the guarantee hold?

- An attacker who knows the card moves every reading within the limits to the worst side (1% for each reading, 20% for the amplifier). **Among answers with the guarantee, not a single one may change.** One change would mean that the proof or the program is wrong.
- Forged sheets of five kinds: how many does the checker reject? The honest sheets must all be accepted.
- Nine disturbances of the recording itself, on 40 nights each from Boston and The Hague: amplifier too low or too high by 20%, half and double, two levels of noise, sweat, one side of the head lost, loose contacts. The guarantee promises nothing here. The checker passes a disturbance if its proven answers are right as often as without it, to within 5 points, or if it proves fewer than 5% of the answers.

### 4. Does the proof point at the right place?

In prefSLEEP-8, whenever a spindle reading is among the six strongest reasons for stage N2: did an expert mark a spindle in the two seconds with the largest reading? This is compared with a random place in the same epoch and with the place that matters most to the reader. Eight people are few, so this is a description and not a test.

### 5. The same ruler for other questions

- Newborns: four grades of brain activity after a lack of oxygen. Ten-fold cross-validation over babies, three times, all settings chosen inside the learning part. Compared are the ruler, the ruler without microvolts, a points card, BrainCodes frozen, and BrainCodes with the loudness of each channel added back. The recordings and their grades are looked at for the first time in the main run.
- Mental arithmetic: the published split, and every person tested once.

### 6. How many labelled nights are needed?

Cards, readers and readouts learned from 10, 30, 100, 300 and all nights. A description.

### 7. How fast and how big?

Seconds for a night of eight hours on one processor core, and the number of weights.

## Statistics

People are the unit. Intervals are the middle 95% of 10,000 random samples of people, drawn with repetition; two systems are always compared on the same samples. p values are two-sided, come from the same samples, and are corrected with Holm's method within each family.

## Rules

- The quick run (`configs/quick.yaml`) only tests the program. Nothing is decided from it.
- The settings are those of `configs/main.yaml`. Nothing is tuned after a test result has been seen.
- If a mistake in the program is found, it is corrected, everything that it touched is run again, and the change is listed below.
- All results are published, also those against the method.

## Changes after this date

**29 December 2026, during the main run. No system had been scored on a test person.** The run stopped in stage 4 of 8, because the memory of the GPU was full. PyTorch keeps a plan in GPU memory for every length of a Fourier transform, and every night has a length of its own. On the machine of the study every night left 0.83 GB behind, so 48 GB were full after about 56 nights. These plans are now removed before each night (`make_room` in [braincodes.py](../src/eegproof/braincodes.py)). No formula, setting or question changed. Stages 1 to 3 (the recordings and the reader) were finished and do not use this part of the program, so they were kept, and the run went on with stage 4. The fingerprint of the study code changed from `f0ba4ac110` to `f3086a2dc3`. The small study on made-up recordings gives the same numbers with both versions. Outside of the study code, the program now tests the memory of the GPU before it starts, and starts again by itself after an error.

**29 December 2026, during the main run: a second machine.** While the first machine trained BrainCodes, a second one with the same kind of GPU did the parts that do not need it: the points cards, the learning curve, the further questions, the answers of the card and of the reader, and the attacks ([second_machine.sh](../hpc/second_machine.sh)). It used the same program, settings and random numbers. A test compares both ways on made-up recordings: the answers are the same.

**29 December 2026, after the results were opened: the labels of the Dreem test were at the wrong time.** In the first results every system, BrainCodes included, had a kappa between 0.10 and 0.15 on the sleep apnea nights, although two experts agreed with each other in more than three of four epochs. The mistake was in this program. The five experts scored whole recordings, but the published files hold only the part from lights off to lights on, and do not say where it starts. The program gave the first mark to the first epoch of the file. In 51 of the 55 sleep apnea recordings and in 2 of the 25 healthy ones, the labels were therefore 4 to 229 minutes away from the signal they belong to.

*How it was corrected.* Every file also has a list of stages of its own, which is close to the majority of the five experts. The program now moves this list along the marks to the place where they agree best (`first_mark` in [sources.py](../src/eegproof/sources.py)). No answer of any system is used for this. The place is clear: there, 67% to 94% of the marks are the same as in the list, and at least 11 points fewer at every place that is more than five minutes away. Two other facts say the same. In 49 of the 51 sleep apnea recordings it is exactly the first epoch that all five experts scored, and in the other two it is two epochs earlier. In both healthy recordings it is epoch 60, and the authors' own evaluation program also skips the first 60 epochs of two healthy recordings.

*What it touched.* Nothing was learned or chosen with these labels, and no answer depends on them. So the stored answers were kept, and the statistics, tables and figures were made again. Kappa with the wrong labels, and with the right ones:

| | Card | BrainCodes, trained further | BrainCodes, frozen | Reader, trained further |
|---|---|---|---|---|
| Dreem, sleep apnea | 0.133 → **0.710** | 0.119 → **0.680** | 0.105 → **0.593** | 0.143 → **0.750** |
| Dreem, healthy sleepers | 0.707 → **0.764** | 0.688 → **0.744** | 0.592 → **0.637** | 0.741 → **0.800** |

*What prevents it now.* A comparison of systems does not show such a mistake, because all of them fail in the same way. The report therefore moves the answers of the card and of the reader along the labels of every recording of every test, and names the recordings in which both fit well at another place. With the wrong labels it names 49 of the 53 recordings that were wrong, and no other. With the right ones it names none of the Dreem recordings, and 2 of the 748 in all tests: SN025 and SN027 from The Hague, whose labels seem to be one minute and half a minute late. In these two, the label file and the recording start at the same time, so the labels were left as they were published.

**29 December 2026: the form of the code.** Long lines were broken so that the program is easier to read. Apart from the correction above, the program does the same as before. The fingerprint of the study code changed from `f3086a2dc3`, which gave all answers, to `d5fda688d3`, which wrote the report.
