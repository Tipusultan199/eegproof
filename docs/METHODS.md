# Methods

The short version is in the [README](../README.md), the questions and the statistics are in the [analysis plan](ANALYSIS_PLAN.md). This page says exactly what the program does. File names in brackets lead to the code.

1. [Recordings](#1-recordings)
2. [The ruler](#2-the-ruler)
3. [The sheet](#3-the-sheet)
4. [The points card](#4-the-points-card)
5. [The checker, and why the guarantee holds](#5-the-checker-and-why-the-guarantee-holds)
6. [Which recordings the card knows](#6-which-recordings-the-card-knows)
7. [The reader](#7-the-reader)
8. [BrainCodes](#8-braincodes)
9. [The tests](#9-the-tests)
10. [Statistics](#10-statistics)
11. [Limits](#11-limits)

## 1. Recordings

[sources.py](../src/eegproof/sources.py), [prepare.py](../src/eegproof/prepare.py), [signals.py](../src/eegproof/signals.py)

Every recording is brought to microvolts at 100 Hz and stored as whole numbers of 0.1 µV. Resampling passes up to 45 Hz. No other filter is applied, and no recording is scaled to a standard loudness, because the loudness is part of the information.

| Dataset | Electrodes that are used |
|---|---|
| Boston | F3, F4, C3, C4, O1, O2 against the ear on the other side, left eye, chin |
| The Hague | F4, C3, C4, O2 against the ear, left eye, chin |
| Zaragoza, laboratory | F3, F4, C3, C4, O1, O2, chin |
| Zaragoza, headband | AF7, AF8 |
| Dreem | F3, F4, C3, C4, O1, O2 as far as they were recorded or can be calculated from the recorded pairs, chin |
| Leiden | Fpz-Cz and Pz-Oz; the night with 30 minutes of wake on both sides, as is usual for this dataset |
| At home | the headband channel that the experts looked at (left side, or its partner) |

Leiden and the recordings at home measure between two electrodes on the head instead of against the ear. The points cards for them are learned from the Boston nights after those were turned into the same kind of signal: front minus middle, and middle minus back.

An epoch in which no electrode on the head recorded anything gets no label.

The experts of the Dreem nights scored whole recordings, but most of the files start later, when the light was turned off. The files do not say when that was. They do have a list of stages of their own, close to the majority of the five experts. The program moves this list along the experts' marks to the place where they agree best, and refuses a recording if this place is not clear.

After the study, the report checks every recording of every test: do the answers of the card and of the reader fit better if they are moved along the labels? If the labels started at the wrong time, all systems would fail in the same way, and a comparison between them would not show it.

## 2. The ruler

[ruler.py](../src/eegproof/ruler.py)

The ruler looks at two seconds of one channel. A new window starts every second. The straight line through the window is removed first. Brain and eye channels are measured from 0.5 to 30 Hz and the chin from 10 to 45 Hz, because every laboratory keeps these ranges.

| Measure of a brain or eye channel | Unit | How it is measured |
|---|---|---|
| height of the signal | µV | highest minus lowest point |
| height in the calmest half second | µV | the same for the calmest of seven half seconds |
| slow-wave height | µV | highest minus lowest point at 0.5-2 Hz |
| line length | µV/s | how far the drawn line moves up and down in a second |
| jump | µV | largest change within 0.05 s |
| spindle height | µV | height of a steady wave that is as strong as the strongest half second at 11-16 Hz |
| alpha height | µV | the same at 7.5-11 Hz |
| delta, theta, alpha, sigma, beta strength | µV | square root of the power at 0.5-4, 4-8, 8-12, 12-16 and 16-30 Hz (Hann window) |
| delta, theta, alpha, sigma, beta share | % | the same powers, as shares of their sum |
| slow-wave part, spindle part | % | slow-wave height and spindle height, as shares of the height |
| main frequency | Hz | the frequency from 3 to 30 Hz that stands out most from the general fall towards high frequencies |
| clearness of the main frequency | dB | how far it stands out |

| Measure of the chin muscle | Unit | How it is measured |
|---|---|---|
| muscle tone, and in the calmest half second | µV | highest minus lowest point at 10-45 Hz |
| muscle line length | µV/s | as above |
| muscle strength at 16-30 Hz and at 30-45 Hz | µV | square root of the power |

One more measure compares two channels: *eyes move like the front* is the correlation of the eye channel with the average of the front electrodes. Eye movements look opposite in the two, slow brain waves look alike.

## 3. The sheet

[sheet.py](../src/eegproof/sheet.py)

For every epoch of 30 seconds and every place (front, middle, back, eye, chin) the sheet holds the average, the largest and the smallest reading of the 29 windows that lie completely inside the epoch, averaged over the electrodes of that place.

- A window that is flatter than 0.5 µV recorded nothing and does not count. An electrode without a single other window in an epoch is left out of the average.
- Readings in microvolts are written down a second time as a multiple of what is *usual* for this person in this night: the middle value of all epochs with a signal, and for the chin the calmest tenth.
- The chin is only used relative to its usual level, because its loudness depends on how the electrodes are glued on.

## 4. The points card

[card.py](../src/eegproof/card.py)

A card has 100 lines. A line is one reading, for example "largest spindle height, middle". Its range is cut into ten steps, and every step gives whole-number points between −20 and 20 to each of the five stages. The ten epochs before and after count too, with a table of whole percentages that says how much points for one stage in a neighbouring epoch speak for each stage now. The stage with the most points is the answer.

```
points(t, stage) = 100 · start(stage) + sum over d = -10 ... 10 and all stages s of
                   percent(d, s, stage) · (sum over all lines of points(line, step of its reading in epoch t + d, s))
```

The epoch itself counts with exactly 100 percent. All of this is whole-number arithmetic.

**Learning.** The step limits are the tenths of the learning data. Points and percentages are learned together (logistic regression with cross-entropy, rare stages count more by the square root of how rare they are, penalties on differences between neighbouring steps and on large points). All possible lines take part at first, with a penalty that switches off lines without much use. Then the 100 strongest lines are learned again alone and everything is rounded to whole numbers.

**Two teachers.** Each card is learned once from the experts' labels on the labelled nights, and once from the opinion of the reader on all nights, also those without labels. The teacher and the strength of the smoothing are chosen on the nights for settings.

## 5. The checker, and why the guarantee holds

[checker.py](../src/eegproof/checker.py) needs NumPy and nothing else. It gets a recording, a card, and a claim (readings and answers), and

1. measures the recording again and compares every reading with the claim (limit: 0.5%, for correlations 0.005),
2. adds the points again and looks whether the answer follows,
3. works out the smallest lead that the answer can have when the readings are not exact,
4. looks whether the recording is of a kind that the card knows ([section 6](#6-which-recordings-the-card-knows)).

| Verdict | When |
|---|---|
| `proven` | all four steps are passed |
| `not proven: a small error could change it` | the smallest lead is zero or less |
| `not proven: unusual recording` | step 4 fails |
| `rejected: a reading is wrong` | step 1 fails in this epoch or in one that counts for it |
| `rejected: the answer does not follow` | step 2 fails |
| `rejected: another card` | the claim belongs to another card, or its size does not fit |

### What the guarantee says

Write *v* for a reading on the sheet. The true value may be another one:

```
v' = v · g · (1 + e)     readings in microvolts
v' = v · (1 + e)         shares, frequencies, clearness, and multiples of the usual level
v' = v + e               correlations
```

Here *g* is the error of the amplifier, the same for the whole recording, anywhere from 0.8 to 1.2. The error *e* is anywhere from −0.01 to 0.01, and it can be different for every line and every epoch.

**If the lead that the checker works out is above zero, then no such error changes the answer.**

### How the lead is worked out

The range of *g* is cut into 20 slices of 0.02. In each slice, and against each other stage *b*:

- Every reading can only be in a small interval: from *v* · (lower end of the slice) · 0.99 to *v* · (upper end of the slice) · 1.01, and correspondingly for the other kinds of readings.
- The two ends of the interval lie on two steps of the line. The line contributes the smallest advantage over *b* that it has on these two steps or on any step between them.
- These contributions are added over all lines and all 21 epochs that count.

The lead of an epoch is the smallest of these sums over all slices and all stages *b*.

### Why this is enough

Take any allowed error. Its *g* lies in one of the slices, because the slices cover the whole range.

In this slice, *v'* lies inside the interval of its reading: all readings in microvolts are zero or larger, so the product is smallest when each factor is smallest and largest when each factor is largest. The step of a reading never goes down when the reading goes up, so the step of *v'* is one of those between the two ends. What the line contributes with *v'* is therefore at least the smallest contribution that was used.

This is true for every line and every epoch that counts, so it is true for the sum: with this error, the answer leads stage *b* by at least the number that was worked out for this slice, and that is at least the lead. If the lead is above zero, the answer is strictly ahead of every other stage *b*, so it is still the answer.

Points, percentages and sums are whole numbers, so nothing is rounded there. The only rounding is in the multiplication of a reading with a factor. The intervals are widened by one part in a billion, far more than this rounding can be. ∎

The lead is a lower limit. Because each line may take its worst step in its own way, a real error might do less harm. The checker can call an answer "not proven" although no allowed error would change it, but never the other way round.

The program tests this claim with an attacker who knows the card (section 9), and [the tests](../tests/test_checker.py) do the same with random cards.

### What the guarantee does not say

It does not say that the answer is right. It also does not cover errors that are larger than the limits, electrodes in the wrong place, or a night that is unlike all others. For those there is step 4, which is a statistical test and not a guarantee.

## 6. Which recordings the card knows

[card.py](../src/eegproof/card.py), `know`

A card carries two sets of ranges, taken from all nights that it could learn from. No labels are needed for them.

- For each of its lines: the range that holds 99% of the epochs.
- For every measure at every place on the head: the range that holds 99% of the nights for the value that is usual in a night. Cards without microvolts leave out the measures in microvolts.

A few readings outside are normal. The nights for settings decide how many: the limits are set so that 95% of their epochs and 95% of the nights pass. An epoch is known if it passes and the night passes.

A laboratory can let the card get to know its own recordings, again without labels: the ranges are then widened so that they also hold 99% of those. The main results do not use this. It is reported separately, with the people divided into two halves that never judge themselves.

## 7. The reader

[reader.py](../src/eegproof/reader.py), [training.py](../src/eegproof/training.py)

**Input.** Two seconds of one channel, a new piece every second, become 438 numbers: the power at 0.5-20 Hz in steps of 0.5 Hz, the power in seven half-second pieces at 2-44 Hz, both once more relative to what is usual for this channel in this recording, and the shape of the slow waves. The loudness stays in, except for the chin.

**Network.** A transformer with five blocks of width 256 and 5.0 million weights. In every block each channel first looks along time, then the channels look at each other, then each piece is processed alone. A channel is described by its kind (brain, eye, muscle) and its area on the head, so any set of electrodes can be read.

**Learning without labels.** 40 to 60% of the time is hidden, in blocks of 4 to 16 seconds; in half of the recordings in all channels at once. The network fills in the powers that were there. Only pieces that share no sample with a visible piece are judged. Channels are left out at random, and loudness and tone are changed a little, as another amplifier would. The nights for learning are used, labelled or not, and none of a test.

**Learning with labels.** The numbers of each epoch are averaged separately for brain, eyes and muscle. A small transformer with two blocks looks along 80 epochs of the night and gives the stage of each. Both parts are trained, the reader with a quarter of the learning rate. Of four states during the training, the one that does best on 40 nights for settings is kept.

**Frozen, with a small readout.** The reader stays as it was after learning without labels. A readout with at most one hidden layer, and a table for ten neighbouring epochs on each side, is learned on top. Its strength of regularization and its size are chosen on the nights for settings.

## 8. BrainCodes

[braincodes.py](../src/eegproof/braincodes.py)

Code and weights come from the official repositories at fixed versions and are checked against checksums. They are not part of this repository.

- Input as its authors suggest: 250 Hz, 0.5-40 Hz, 30 seconds. It reads brain channels only.
- Training further follows section 3.3 of the paper: AdamW with a decay of 0.01, a learning rate of 5e-4 with warm-up and cosine, label smoothing of 0.1, rare stages count more by the square root of how rare they are, and the tokenizer stays frozen.
- One thing is added in its favour: the same small transformer along the night that the reader has (40 epochs at a time). The paper judges every 30 seconds alone.
- During the training it sees all six electrodes, one from each area, or the front alone, so that it can also be used with fewer electrodes.
- The frozen version gets the same readout as the frozen reader, with the same search for settings.
- On a GPU both networks are trained in half precision. BrainCodes makes a table of positions in time when it is first used. This program makes that table in full precision, as the authors' own interface does. Half precision would round it, and BrainCodes would look worse than it is.

## 9. The tests

**An attacker within the limits** ([tamper.py](../src/eegproof/tamper.py)). For 21 amplifier errors from −20% to +20%, the attacker moves every reading to its worst side by exactly 1%, against each other stage, and adds four rounds of random errors. It counts how many answers change, with and without the guarantee.

**Forged sheets.** One epoch in 21 is forged: one reading changed by 2%, the sheet of another epoch, the sheet of another person, or another answer. In a fifth test the sheet belongs to another card. A correlation close to zero changes by less than the limit when it is changed by 2%, so a small part of the first kind is not a forgery that matters and is accepted.

**Disturbed recordings.** The recording itself is changed, then everything runs as usual:

| Disturbance | What is done |
|---|---|
| amplifier 20% too low, 20% too high, half, double | all channels times 0.8, 1.2, 0.5, 2 |
| noise | white noise with a standard deviation of 5 or 15 µV on all channels |
| sweat | slow waves below 0.4 Hz with a standard deviation of 50 µV on all brain and eye channels |
| left side lost | F3, C3 and O1 record nothing |
| loose contact | every channel is lost for 10 of every 60 seconds, each at other times |

The networks have no proof. They count as sure above the line that lets through as many undisturbed answers as the card proves.

**Spindles** ([evidence.py](../src/eegproof/evidence.py)). For the card, the place is the window with the largest reading of the spindle line that counts most. For the reader, each window is hidden in turn, and the place is where the chance of N2 falls most. A place is right if the middle of a marked spindle lies in it.

**Newborns** ([small.py](../src/eegproof/small.py)). The ruler reads eight pairs of electrodes, as the makers of the dataset suggest. The middle value of all epochs in the hour is given to a logistic regression, or to a points card without neighbours. BrainCodes gives its average description of the hour to the same logistic regression. BrainCodes divides every channel by its own loudness before it looks at it; "BrainCodes and loudness" adds this one number per channel back.

**Mental arithmetic.** Windows of five seconds and the same logistic regression for both. The published split has four test people, so every person is also tested once.

**Labelled nights.** Cards, readers and readouts are learned again from 10, 30, 100 and 300 nights. The first two numbers are repeated with another random choice of nights. "Card taught by the reader" learns from the opinion of a reader that saw the same few labels, on these nights and on 300 nights without labels.

**Speed** ([speed.py](../src/eegproof/speed.py)). One processor core, one night. The networks read the first hour, or the first ten minutes for BrainCodes, and the time is multiplied.

## 10. Statistics

[stats.py](../src/eegproof/stats.py), [evaluate.py](../src/eegproof/evaluate.py)

Kappa and the other scores are calculated from all epochs of a test together. For the intervals, people are drawn at random with repetition 10,000 times, always with all their nights, and the score is calculated again. Differences use the same draws for both systems. The two-sided p value is twice the share of draws in which the difference has the other sign or is zero. Holm's method corrects for the number of comparisons in a family.

## 11. Limits

- The experts are the measure, and experts disagree. In the Dreem nights this can be seen directly.
- Everything was learned in one hospital, from people who were examined for sleep disorders.
- The card only knows what the ruler reads. The scoring rules know more, for example K-complexes and the order of events within an epoch.
- A proof is about one answer from one card. It does not replace a person who looks at the recording.
- This is research software and not a medical device.
