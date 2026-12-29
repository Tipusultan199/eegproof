# Results

Made by `eegproof report` from the stored answers; no number here was typed by hand.

Learned from 794 labelled nights and 989 nights without labels from Boston; settings chosen on 100 other nights. All tests are on people that nothing was learned from. Intervals: 95% over people (10,000 random samples of people).

## 1. How good are the answers?

Cohen's kappa for five sleep stages. With several trained copies: the average of the copies.

| Test | People | Nights | Epochs | EEGProof card | BrainCodes, trained further | BrainCodes, frozen | EEGProof reader, trained further | EEGProof reader, frozen | EEGProof card without microvolts | EEGProof card with brain channels only | EEGProof reader with brain channels only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Boston, new people | 100 | 100 | 89,704 | 0.719 (0.688 to 0.743) | 0.734 (0.704 to 0.759) | 0.674 (0.642 to 0.702) | 0.756 (0.728 to 0.778) | 0.718 (0.688 to 0.743) | 0.717 (0.689 to 0.740) | 0.703 (0.672 to 0.730) | 0.744 (0.716 to 0.768) |
| The Hague | 151 | 151 | 137,187 | 0.707 (0.687 to 0.725) | 0.705 (0.684 to 0.724) | 0.582 (0.553 to 0.610) | 0.745 (0.728 to 0.761) | 0.707 (0.688 to 0.725) | 0.674 (0.652 to 0.694) | 0.683 (0.661 to 0.702) | 0.751 (0.734 to 0.767) |
| Zaragoza, laboratory | 100 | 128 | 119,727 | 0.646 (0.623 to 0.667) | 0.648 (0.626 to 0.669) | 0.588 (0.560 to 0.616) | 0.674 (0.655 to 0.692) | 0.626 (0.600 to 0.652) | 0.640 (0.618 to 0.660) | 0.648 (0.624 to 0.670) | 0.664 (0.645 to 0.683) |
| Zaragoza, headband | 100 | 128 | 116,985 | 0.559 (0.527 to 0.591) | 0.588 (0.565 to 0.610) |  | 0.628 (0.606 to 0.650) |  | 0.556 (0.523 to 0.588) |  |  |
| Dreem, healthy sleepers | 25 | 25 | 24,663 | 0.764 (0.731 to 0.792) | 0.744 (0.713 to 0.774) | 0.637 (0.586 to 0.681) | 0.800 (0.770 to 0.828) | 0.755 (0.720 to 0.788) | 0.750 (0.719 to 0.778) | 0.754 (0.720 to 0.784) | 0.789 (0.758 to 0.818) |
| Dreem, sleep apnea | 55 | 55 | 53,144 | 0.710 (0.671 to 0.744) | 0.680 (0.641 to 0.717) | 0.593 (0.546 to 0.637) | 0.750 (0.721 to 0.777) | 0.712 (0.679 to 0.742) | 0.683 (0.641 to 0.721) | 0.708 (0.670 to 0.742) | 0.742 (0.713 to 0.768) |
| Leiden (Sleep-EDF) | 78 | 153 | 195,469 | 0.692 (0.666 to 0.716) |  |  | 0.758 (0.738 to 0.776) |  |  |  |  |
| At home (prefSLEEP-8) | 8 | 8 | 7,775 | 0.548 (0.458 to 0.634) |  |  | 0.545 (0.450 to 0.645) |  |  |  |  |

Epochs in which no electrode on the head recorded anything are not scored, for any system: 580 in Boston, new people, 56 in The Hague, 181 in Zaragoza, laboratory, 2,774 in Zaragoza, headband, 2 in Dreem, healthy sleepers, 92 in Dreem, sleep apnea.

Do the labels start at the same time as the recordings? To test this, the answers of the card and of the reader were moved along the labels. In 2 of 748 recordings both fit well at the same other place (kappa 0.4 or more, and at least 0.05 better): SN025 (moved by +2 epochs: 0.82 instead of 0.60); SN027 (moved by +1 epochs: 0.68 instead of 0.62).

<details><summary>Accuracy, average F1 and balanced accuracy</summary>

Accuracy:

| Test | EEGProof card | BrainCodes, trained further | BrainCodes, frozen | EEGProof reader, trained further | EEGProof reader, frozen | EEGProof card without microvolts | EEGProof card with brain channels only | EEGProof reader with brain channels only |
|---|---|---|---|---|---|---|---|---|
| Boston, new people | 78.8% (76.5 to 80.7) | 79.8% (77.6 to 81.7) | 75.2% (72.7 to 77.3) | 81.5% (79.5 to 83.2) | 78.7% (76.5 to 80.6) | 78.7% (76.6 to 80.5) | 77.6% (75.3 to 79.7) | 80.5% (78.4 to 82.3) |
| The Hague | 77.9% (76.3 to 79.3) | 77.6% (76.1 to 79.1) | 68.2% (65.9 to 70.4) | 80.7% (79.4 to 81.9) | 77.9% (76.4 to 79.3) | 75.5% (73.8 to 77.0) | 76.3% (74.7 to 77.7) | 81.0% (79.7 to 82.3) |
| Zaragoza, laboratory | 75.8% (74.2 to 77.4) | 75.9% (74.3 to 77.4) | 71.9% (69.7 to 74.0) | 77.7% (76.4 to 79.0) | 74.4% (72.4 to 76.4) | 75.4% (73.8 to 76.9) | 76.2% (74.5 to 77.8) | 76.9% (75.5 to 78.2) |
| Zaragoza, headband | 70.3% (68.1 to 72.6) | 71.2% (69.5 to 72.9) |  | 74.4% (72.7 to 75.9) |  | 69.9% (67.5 to 72.2) |  |  |
| Dreem, healthy sleepers | 83.4% (81.1 to 85.5) | 81.9% (79.7 to 84.0) | 75.1% (71.8 to 78.1) | 85.9% (83.8 to 87.9) | 82.8% (80.3 to 85.3) | 82.5% (80.3 to 84.5) | 82.9% (80.4 to 85.0) | 85.1% (82.9 to 87.1) |
| Dreem, sleep apnea | 79.7% (76.9 to 82.2) | 77.1% (74.1 to 79.9) | 71.6% (68.2 to 74.9) | 82.3% (80.0 to 84.3) | 79.8% (77.4 to 82.1) | 77.8% (74.8 to 80.6) | 79.7% (76.9 to 82.1) | 81.6% (79.4 to 83.6) |
| Leiden (Sleep-EDF) | 77.2% (75.3 to 79.0) |  |  | 82.1% (80.6 to 83.5) |  |  |  |  |
| At home (prefSLEEP-8) | 70.3% (63.9 to 76.8) |  |  | 70.0% (63.0 to 77.2) |  |  |  |  |

F1:

| Test | EEGProof card | BrainCodes, trained further | BrainCodes, frozen | EEGProof reader, trained further | EEGProof reader, frozen | EEGProof card without microvolts | EEGProof card with brain channels only | EEGProof reader with brain channels only |
|---|---|---|---|---|---|---|---|---|
| Boston, new people | 77.8% (75.5 to 79.5) | 79.3% (77.2 to 81.1) | 74.0% (71.6 to 76.1) | 81.0% (79.1 to 82.6) | 77.9% (75.7 to 79.6) | 77.7% (75.7 to 79.3) | 76.3% (74.1 to 78.1) | 79.9% (77.8 to 81.6) |
| The Hague | 74.8% (73.4 to 76.0) | 75.8% (74.3 to 77.1) | 63.5% (61.4 to 65.5) | 79.0% (77.9 to 80.1) | 75.8% (74.4 to 77.1) | 73.0% (71.4 to 74.4) | 72.9% (71.3 to 74.2) | 79.0% (77.9 to 80.1) |
| Zaragoza, laboratory | 66.8% (64.9 to 68.7) | 67.9% (65.9 to 69.8) | 62.9% (60.5 to 65.1) | 69.8% (67.8 to 71.6) | 65.4% (63.3 to 67.4) | 66.5% (64.6 to 68.3) | 66.8% (64.7 to 68.6) | 69.2% (67.3 to 71.1) |
| Zaragoza, headband | 59.9% (57.5 to 62.2) | 63.2% (61.3 to 65.1) |  | 66.3% (64.4 to 68.2) |  | 59.5% (57.0 to 61.9) |  |  |
| Dreem, healthy sleepers | 76.9% (74.1 to 79.3) | 76.6% (74.1 to 78.9) | 64.4% (60.2 to 67.8) | 81.5% (79.3 to 83.5) | 77.5% (74.7 to 80.1) | 76.0% (73.1 to 78.3) | 75.0% (71.9 to 77.4) | 80.5% (78.1 to 82.5) |
| Dreem, sleep apnea | 71.9% (69.2 to 74.4) | 70.1% (67.1 to 72.9) | 61.1% (57.7 to 64.4) | 76.6% (74.5 to 78.6) | 72.1% (69.7 to 74.4) | 69.7% (66.7 to 72.5) | 71.3% (68.5 to 73.9) | 75.8% (73.6 to 77.8) |
| Leiden (Sleep-EDF) | 70.3% (67.9 to 72.5) |  |  | 76.4% (74.5 to 78.0) |  |  |  |  |
| At home (prefSLEEP-8) | 55.6% (50.8 to 60.0) |  |  | 57.4% (51.2 to 64.0) |  |  |  |  |

Balanced accuracy:

| Test | EEGProof card | BrainCodes, trained further | BrainCodes, frozen | EEGProof reader, trained further | EEGProof reader, frozen | EEGProof card without microvolts | EEGProof card with brain channels only | EEGProof reader with brain channels only |
|---|---|---|---|---|---|---|---|---|
| Boston, new people | 78.6% (76.5 to 80.3) | 80.7% (78.6 to 82.4) | 75.8% (73.7 to 77.6) | 82.2% (80.2 to 83.8) | 78.8% (76.6 to 80.6) | 78.2% (76.1 to 80.0) | 77.2% (75.1 to 79.0) | 81.8% (79.9 to 83.4) |
| The Hague | 74.2% (72.9 to 75.4) | 75.2% (73.7 to 76.6) | 65.1% (63.2 to 66.8) | 78.6% (77.4 to 79.7) | 74.6% (73.2 to 76.0) | 72.1% (70.5 to 73.5) | 71.4% (69.8 to 72.8) | 78.8% (77.6 to 79.9) |
| Zaragoza, laboratory | 82.2% (80.8 to 83.7) | 84.0% (82.6 to 85.4) | 75.9% (74.1 to 77.6) | 86.2% (84.9 to 87.3) | 80.5% (78.8 to 82.2) | 81.8% (80.2 to 83.2) | 81.3% (79.5 to 82.8) | 85.8% (84.6 to 87.0) |
| Zaragoza, headband | 72.0% (69.2 to 74.7) | 79.3% (77.7 to 80.9) |  | 82.6% (81.1 to 84.0) |  | 71.8% (68.9 to 74.4) |  |  |
| Dreem, healthy sleepers | 77.7% (75.1 to 79.9) | 78.9% (76.3 to 81.1) | 64.8% (61.1 to 68.0) | 83.4% (81.4 to 85.1) | 78.2% (75.4 to 80.7) | 76.9% (74.2 to 79.2) | 75.4% (72.8 to 77.7) | 82.5% (80.3 to 84.3) |
| Dreem, sleep apnea | 75.7% (72.8 to 78.4) | 76.5% (73.7 to 79.1) | 65.2% (62.2 to 68.1) | 82.5% (80.7 to 84.3) | 75.9% (73.6 to 78.1) | 73.8% (70.8 to 76.5) | 74.7% (72.0 to 77.4) | 81.8% (79.9 to 83.6) |
| Leiden (Sleep-EDF) | 74.4% (72.7 to 76.0) |  |  | 79.9% (78.7 to 81.1) |  |  |  |  |
| At home (prefSLEEP-8) | 62.2% (57.9 to 68.3) |  |  | 64.2% (57.4 to 72.7) |  |  |  |  |

F1 of each stage:

| Test | System | W | N1 | N2 | N3 | R |
|---|---|---|---|---|---|---|
| Boston, new people | EEGProof card | 82% | 58% | 82% | 81% | 85% |
| Boston, new people | BrainCodes, trained further | 85% | 63% | 82% | 81% | 86% |
| Boston, new people | BrainCodes, frozen | 82% | 54% | 79% | 79% | 76% |
| Boston, new people | EEGProof reader, trained further | 86% | 65% | 84% | 83% | 88% |
| Boston, new people | EEGProof reader, frozen | 83% | 59% | 82% | 82% | 84% |
| Boston, new people | EEGProof card without microvolts | 83% | 58% | 82% | 81% | 85% |
| Boston, new people | EEGProof card with brain channels only | 82% | 56% | 81% | 81% | 81% |
| Boston, new people | EEGProof reader with brain channels only | 86% | 64% | 82% | 82% | 86% |
| The Hague | EEGProof card | 83% | 45% | 80% | 79% | 85% |
| The Hague | BrainCodes, trained further | 84% | 52% | 80% | 77% | 86% |
| The Hague | BrainCodes, frozen | 78% | 29% | 70% | 72% | 69% |
| The Hague | EEGProof reader, trained further | 87% | 55% | 82% | 81% | 89% |
| The Hague | EEGProof reader, frozen | 85% | 50% | 80% | 80% | 85% |
| The Hague | EEGProof card without microvolts | 83% | 47% | 78% | 72% | 85% |
| The Hague | EEGProof card with brain channels only | 83% | 43% | 79% | 78% | 81% |
| The Hague | EEGProof reader with brain channels only | 87% | 54% | 83% | 84% | 88% |
| Zaragoza, laboratory | EEGProof card | 85% | 37% | 81% | 45% | 87% |
| Zaragoza, laboratory | BrainCodes, trained further | 86% | 45% | 80% | 41% | 87% |
| Zaragoza, laboratory | BrainCodes, frozen | 82% | 39% | 77% | 44% | 71% |
| Zaragoza, laboratory | EEGProof reader, trained further | 89% | 45% | 81% | 43% | 90% |
| Zaragoza, laboratory | EEGProof reader, frozen | 83% | 32% | 81% | 46% | 85% |
| Zaragoza, laboratory | EEGProof card without microvolts | 85% | 38% | 80% | 42% | 87% |
| Zaragoza, laboratory | EEGProof card with brain channels only | 84% | 38% | 82% | 45% | 85% |
| Zaragoza, laboratory | EEGProof reader with brain channels only | 89% | 46% | 81% | 41% | 90% |
| Zaragoza, headband | EEGProof card | 79% | 30% | 77% | 40% | 74% |
| Zaragoza, headband | BrainCodes, trained further | 83% | 38% | 77% | 37% | 82% |
| Zaragoza, headband | EEGProof reader, trained further | 84% | 41% | 79% | 41% | 87% |
| Zaragoza, headband | EEGProof card without microvolts | 79% | 28% | 77% | 40% | 74% |
| Dreem, healthy sleepers | EEGProof card | 80% | 48% | 87% | 81% | 89% |
| Dreem, healthy sleepers | BrainCodes, trained further | 76% | 55% | 85% | 77% | 90% |
| Dreem, healthy sleepers | BrainCodes, frozen | 60% | 25% | 80% | 75% | 82% |
| Dreem, healthy sleepers | EEGProof reader, trained further | 83% | 62% | 89% | 83% | 92% |
| Dreem, healthy sleepers | EEGProof reader, frozen | 83% | 51% | 85% | 80% | 87% |
| Dreem, healthy sleepers | EEGProof card without microvolts | 77% | 48% | 86% | 79% | 89% |
| Dreem, healthy sleepers | EEGProof card with brain channels only | 79% | 41% | 87% | 82% | 86% |
| Dreem, healthy sleepers | EEGProof reader with brain channels only | 82% | 60% | 88% | 82% | 90% |
| Dreem, sleep apnea | EEGProof card | 73% | 36% | 86% | 78% | 86% |
| Dreem, sleep apnea | BrainCodes, trained further | 68% | 40% | 84% | 73% | 85% |
| Dreem, sleep apnea | BrainCodes, frozen | 61% | 20% | 79% | 71% | 75% |
| Dreem, sleep apnea | EEGProof reader, trained further | 79% | 47% | 87% | 78% | 92% |
| Dreem, sleep apnea | EEGProof reader, frozen | 74% | 36% | 86% | 78% | 86% |
| Dreem, sleep apnea | EEGProof card without microvolts | 71% | 34% | 84% | 74% | 86% |
| Dreem, sleep apnea | EEGProof card with brain channels only | 72% | 35% | 86% | 79% | 83% |
| Dreem, sleep apnea | EEGProof reader with brain channels only | 79% | 47% | 87% | 76% | 90% |
| Leiden (Sleep-EDF) | EEGProof card | 89% | 40% | 80% | 67% | 75% |
| Leiden (Sleep-EDF) | EEGProof reader, trained further | 93% | 51% | 82% | 71% | 85% |
| At home (prefSLEEP-8) | EEGProof card | 61% | 17% | 80% | 46% | 75% |
| At home (prefSLEEP-8) | EEGProof reader, trained further | 56% | 25% | 78% | 46% | 81% |

</details>

### Main comparisons

Difference in kappa on the same people. p values are corrected for the number of comparisons in Boston and The Hague (Holm).

| Comparison | Difference | p | p corrected |
|---|---|---|---|
| Boston, new people: EEGProof card minus BrainCodes, trained further | -0.015 (-0.027 to -0.003) | 0.014 | 0.027 |
| Boston, new people: EEGProof card minus BrainCodes, frozen | +0.044 (+0.031 to +0.059) | < 0.001 | 0.001 |
| Boston, new people: EEGProof card minus EEGProof reader, trained further | -0.037 (-0.050 to -0.026) | < 0.001 | 0.001 |
| The Hague: EEGProof card minus BrainCodes, trained further | +0.002 (-0.006 to +0.011) | 0.595 | 0.595 |
| The Hague: EEGProof card minus BrainCodes, frozen | +0.125 (+0.105 to +0.145) | < 0.001 | 0.001 |
| The Hague: EEGProof card minus EEGProof reader, trained further | -0.038 (-0.050 to -0.027) | < 0.001 | 0.001 |
| Zaragoza, laboratory: EEGProof card minus BrainCodes, trained further | -0.003 (-0.015 to +0.009) | 0.703 |  |
| Zaragoza, laboratory: EEGProof card minus BrainCodes, frozen | +0.057 (+0.043 to +0.073) | < 0.001 |  |
| Zaragoza, laboratory: EEGProof card minus EEGProof reader, trained further | -0.028 (-0.042 to -0.016) | < 0.001 |  |
| Zaragoza, headband: EEGProof card minus BrainCodes, trained further | -0.029 (-0.050 to -0.007) | 0.013 |  |
| Zaragoza, headband: EEGProof card minus EEGProof reader, trained further | -0.069 (-0.094 to -0.045) | < 0.001 |  |
| Dreem, healthy sleepers: EEGProof card minus BrainCodes, trained further | +0.019 (-0.004 to +0.042) | 0.100 |  |
| Dreem, healthy sleepers: EEGProof card minus BrainCodes, frozen | +0.127 (+0.098 to +0.161) | < 0.001 |  |
| Dreem, healthy sleepers: EEGProof card minus EEGProof reader, trained further | -0.037 (-0.058 to -0.018) | < 0.001 |  |
| Dreem, sleep apnea: EEGProof card minus BrainCodes, trained further | +0.030 (+0.013 to +0.046) | < 0.001 |  |
| Dreem, sleep apnea: EEGProof card minus BrainCodes, frozen | +0.117 (+0.094 to +0.141) | < 0.001 |  |
| Dreem, sleep apnea: EEGProof card minus EEGProof reader, trained further | -0.041 (-0.060 to -0.023) | < 0.001 |  |
| Leiden (Sleep-EDF): EEGProof card minus EEGProof reader, trained further | -0.066 (-0.084 to -0.051) | < 0.001 |  |
| At home (prefSLEEP-8): EEGProof card minus EEGProof reader, trained further | +0.003 (-0.025 to +0.029) | 0.854 |  |

### The same input for both: brain channels only

Difference in kappa on the same people. p values are corrected for the number of comparisons in Boston and The Hague (Holm).

| Comparison | Difference | p | p corrected |
|---|---|---|---|
| Boston, new people: EEGProof card with brain channels only minus BrainCodes, trained further | -0.030 (-0.046 to -0.017) | < 0.001 | < 0.001 |
| Boston, new people: EEGProof reader with brain channels only minus BrainCodes, trained further | +0.010 (+0.003 to +0.018) | 0.007 | 0.007 |
| The Hague: EEGProof card with brain channels only minus BrainCodes, trained further | -0.022 (-0.032 to -0.012) | < 0.001 | < 0.001 |
| The Hague: EEGProof reader with brain channels only minus BrainCodes, trained further | +0.046 (+0.036 to +0.056) | < 0.001 | < 0.001 |
| Zaragoza, laboratory: EEGProof card with brain channels only minus BrainCodes, trained further | -0.001 (-0.012 to +0.010) | 0.935 |  |
| Zaragoza, laboratory: EEGProof reader with brain channels only minus BrainCodes, trained further | +0.016 (+0.006 to +0.027) | < 0.001 |  |
| Dreem, healthy sleepers: EEGProof card with brain channels only minus BrainCodes, trained further | +0.010 (-0.016 to +0.034) | 0.447 |  |
| Dreem, healthy sleepers: EEGProof reader with brain channels only minus BrainCodes, trained further | +0.045 (+0.027 to +0.063) | < 0.001 |  |
| Dreem, sleep apnea: EEGProof card with brain channels only minus BrainCodes, trained further | +0.028 (+0.010 to +0.045) | 0.001 |  |
| Dreem, sleep apnea: EEGProof reader with brain channels only minus BrainCodes, trained further | +0.062 (+0.044 to +0.080) | < 0.001 |  |

### What are microvolts worth?

Difference in kappa on the same people. p values are corrected for the number of comparisons in Boston and The Hague (Holm).

| Comparison | Difference | p | p corrected |
|---|---|---|---|
| Boston, new people: EEGProof card minus EEGProof card without microvolts | +0.002 (-0.007 to +0.009) | 0.658 | 0.658 |
| The Hague: EEGProof card minus EEGProof card without microvolts | +0.033 (+0.026 to +0.040) | < 0.001 | < 0.001 |
| Zaragoza, laboratory: EEGProof card minus EEGProof card without microvolts | +0.006 (-0.001 to +0.012) | 0.070 |  |
| Zaragoza, headband: EEGProof card minus EEGProof card without microvolts | +0.004 (-0.004 to +0.011) | 0.351 |  |
| Dreem, healthy sleepers: EEGProof card minus EEGProof card without microvolts | +0.014 (+0.006 to +0.021) | < 0.001 |  |
| Dreem, sleep apnea: EEGProof card minus EEGProof card without microvolts | +0.027 (+0.018 to +0.036) | < 0.001 |  |

## 2. What is a proof worth?

An answer is proven if it cannot change when every reading is off by 1% and the amplifier by 20% at the same time (the guarantee), and if the recording is of a kind that the card knows.

| Test | Proven | Proven answers right | Other answers right | Difference (points) | All answers right |
|---|---|---|---|---|---|
| Boston, new people | 68.4% (64.3 to 71.8) | 86.7% (84.5 to 88.2) | 61.7% (58.1 to 64.8) | +25.0 (+21.6 to +28.7) | 78.8% (76.5 to 80.7) |
| The Hague | 66.8% (63.5 to 69.8) | 86.0% (84.8 to 87.1) | 61.7% (58.9 to 64.2) | +24.3 (+21.8 to +27.0) | 77.9% (76.3 to 79.3) |
| Zaragoza, laboratory | 55.3% (48.9 to 61.5) | 83.0% (81.4 to 84.6) | 66.9% (63.6 to 69.7) | +16.1 (+13.2 to +19.5) | 75.8% (74.2 to 77.4) |
| Zaragoza, headband | 52.2% (48.1 to 56.1) | 84.3% (82.7 to 86.0) | 55.0% (52.2 to 57.8) | +29.3 (+26.8 to +31.9) | 70.3% (68.1 to 72.6) |
| Dreem, healthy sleepers | 58.5% (45.8 to 70.1) | 89.6% (87.0 to 91.7) | 74.8% (68.3 to 79.5) | +14.8 (+9.7 to +21.4) | 83.4% (81.1 to 85.5) |
| Dreem, sleep apnea | 66.8% (59.8 to 73.0) | 87.7% (85.5 to 89.6) | 63.7% (58.5 to 68.3) | +24.0 (+19.8 to +28.7) | 79.7% (76.9 to 82.2) |
| Leiden (Sleep-EDF) | 74.5% (70.3 to 78.4) | 82.7% (81.0 to 84.3) | 61.2% (57.9 to 64.3) | +21.5 (+18.6 to +24.5) | 77.2% (75.3 to 79.0) |
| At home (prefSLEEP-8) | 37.1% (10.1 to 65.9) | 81.9% (72.2 to 87.8) | 63.5% (57.5 to 68.4) | +18.4 (+8.0 to +26.5) | 70.3% (63.9 to 76.8) |

What does the question about usual recordings do? A new laboratory can also let the card get to know its recordings, without labels; here each half of the people was judged after the card had seen the other half.

| Test | Usual nights | Guarantee alone: share | Guarantee alone: right | Proven: share | Proven: right | After getting to know the laboratory: share | After getting to know the laboratory: right |
|---|---|---|---|---|---|---|---|
| Boston, new people | 95% | 76.1% (74.3 to 77.7) | 86.2% (84.0 to 87.9) | 68.4% (64.3 to 71.8) | 86.7% (84.5 to 88.2) | 69.7% (65.6 to 73.1) | 86.7% (84.6 to 88.3) |
| The Hague | 93% | 75.0% (73.7 to 76.3) | 85.7% (84.3 to 86.9) | 66.8% (63.5 to 69.8) | 86.0% (84.8 to 87.1) | 70.0% (67.2 to 72.5) | 86.0% (84.9 to 87.2) |
| Zaragoza, laboratory | 77% | 79.6% (78.1 to 81.0) | 82.4% (80.8 to 83.8) | 55.3% (48.9 to 61.5) | 83.0% (81.4 to 84.6) | 67.5% (61.9 to 72.7) | 82.6% (81.1 to 84.1) |
| Zaragoza, headband | 91% | 65.3% (63.2 to 67.4) | 80.2% (77.8 to 82.4) | 52.2% (48.1 to 56.1) | 84.3% (82.7 to 86.0) | 59.7% (56.2 to 63.1) | 81.8% (79.9 to 83.8) |
| Dreem, healthy sleepers | 80% | 81.6% (79.5 to 83.4) | 90.2% (88.1 to 92.0) | 58.5% (45.8 to 70.1) | 89.6% (87.0 to 91.7) | 70.6% (60.1 to 79.0) | 90.3% (88.0 to 92.2) |
| Dreem, sleep apnea | 89% | 79.8% (77.6 to 81.8) | 87.5% (85.4 to 89.3) | 66.8% (59.8 to 73.0) | 87.7% (85.5 to 89.6) | 71.6% (65.4 to 76.8) | 87.8% (85.7 to 89.7) |
| Leiden (Sleep-EDF) | 93% | 84.4% (83.0 to 85.7) | 82.6% (80.9 to 84.2) | 74.5% (70.3 to 78.4) | 82.7% (81.0 to 84.3) | 77.8% (73.8 to 81.2) | 82.7% (80.9 to 84.3) |
| At home (prefSLEEP-8) | 50% | 74.6% (65.8 to 82.3) | 78.6% (73.3 to 83.6) | 37.1% (10.1 to 65.9) | 81.9% (72.2 to 87.8) | 64.2% (43.0 to 80.6) | 78.3% (72.0 to 84.0) |

The whole system: the reader answers, and the answer counts as proven when the card proves the same answer.

| Test | Proven | Proven answers right | Other answers right | All answers right |
|---|---|---|---|---|
| Boston, new people | 65.7% (61.7 to 69.2) | 88.5% (86.2 to 90.0) | 68.5% (65.8 to 71.0) | 81.6% (79.6 to 83.4) |
| The Hague | 63.3% (60.1 to 66.3) | 88.3% (87.2 to 89.3) | 67.4% (65.2 to 69.6) | 80.6% (79.3 to 81.9) |
| Zaragoza, laboratory | 53.2% (47.0 to 59.3) | 84.6% (83.1 to 86.1) | 69.6% (66.6 to 72.1) | 77.6% (76.1 to 78.9) |
| Zaragoza, headband | 49.5% (45.4 to 53.4) | 86.3% (84.7 to 87.8) | 63.6% (60.7 to 66.5) | 74.8% (73.2 to 76.4) |
| Dreem, healthy sleepers | 56.4% (44.1 to 67.8) | 91.8% (89.3 to 93.8) | 78.0% (72.4 to 82.3) | 85.8% (83.5 to 87.8) |
| Dreem, sleep apnea | 63.7% (56.8 to 70.0) | 90.5% (89.0 to 91.9) | 68.0% (63.6 to 71.6) | 82.3% (79.9 to 84.5) |
| Leiden (Sleep-EDF) | 69.4% (65.1 to 73.4) | 86.9% (85.6 to 88.2) | 71.2% (68.3 to 73.8) | 82.1% (80.6 to 83.5) |
| At home (prefSLEEP-8) | 33.2% (9.0 to 58.6) | 84.5% (73.4 to 91.5) | 61.6% (55.2 to 67.0) | 69.2% (61.9 to 76.8) |

Is a proof as good as a network's own confidence? For each network, the same number of answers that it is most sure of (this gives no guarantee).

| Test | Card: proven answers right | EEGProof reader, trained further: most sure answers right | BrainCodes, trained further: most sure answers right | card minus reader (points) | card minus BrainCodes (points) |
|---|---|---|---|---|---|
| Boston, new people | 86.7% (84.5 to 88.2) | 90.7% (88.9 to 92.1) | 89.6% (88.3 to 90.8) | -4.1 (-4.9 to -3.1) | -2.9 (-4.7 to -1.6) |
| The Hague | 86.0% (84.8 to 87.1) | 90.8% (89.6 to 91.9) | 88.0% (86.6 to 89.3) | -4.8 (-5.5 to -4.1) | -2.1 (-2.9 to -1.1) |
| Zaragoza, laboratory | 83.0% (81.4 to 84.6) | 87.0% (85.4 to 88.4) | 84.5% (82.7 to 86.2) | -4.0 (-5.1 to -2.8) | -1.5 (-2.8 to -0.2) |
| Zaragoza, headband | 84.3% (82.7 to 86.0) | 85.0% (82.9 to 87.0) | 79.6% (77.4 to 81.7) | -0.7 (-2.2 to +1.0) | +4.8 (+3.1 to +6.4) |
| Dreem, healthy sleepers | 89.6% (87.0 to 91.7) | 97.0% (95.4 to 98.2) | 93.1% (91.0 to 94.9) | -7.4 (-8.9 to -6.1) | -3.5 (-5.2 to -1.5) |
| Dreem, sleep apnea | 87.7% (85.5 to 89.6) | 93.4% (92.1 to 94.6) | 88.4% (86.0 to 90.5) | -5.7 (-7.3 to -4.2) | -0.7 (-2.5 to +1.3) |
| Leiden (Sleep-EDF) | 82.7% (81.0 to 84.3) | 90.4% (89.2 to 91.4) |  | -7.7 (-9.1 to -6.5) |  |
| At home (prefSLEEP-8) | 81.9% (72.2 to 87.8) | 88.5% (81.0 to 93.8) |  | -6.6 (-10.7 to -2.8) |  |

Share of proven answers for each stage that the card gives:

| Test | W | N1 | N2 | N3 | R |
|---|---|---|---|---|---|
| Boston, new people | 68% | 53% | 76% | 56% | 77% |
| The Hague | 63% | 44% | 74% | 55% | 77% |
| Zaragoza, laboratory | 49% | 37% | 64% | 43% | 61% |
| Zaragoza, headband | 47% | 22% | 65% | 40% | 51% |
| Dreem, healthy sleepers | 60% | 37% | 63% | 39% | 70% |
| Dreem, sleep apnea | 63% | 41% | 73% | 50% | 78% |
| Leiden (Sleep-EDF) | 77% | 48% | 81% | 70% | 71% |
| At home (prefSLEEP-8) | 23% | 12% | 42% | 31% | 43% |

### Five experts scored the same nights

Do experts agree with each other more often where the answer is proven?

| Test | Who | All answers | Proven | Not proven |
|---|---|---|---|---|
| Dreem, healthy sleepers | two experts with each other | 79.0% (75.6 to 81.8) | 82.8% (80.2 to 85.3) | 73.8% (68.3 to 78.2) |
| Dreem, healthy sleepers | the card with an expert | 79.1% (76.6 to 81.4) | 85.0% (82.2 to 87.4) | 70.7% (65.6 to 75.0) |
| Dreem, sleep apnea | two experts with each other | 77.5% (75.2 to 79.6) | 81.1% (78.8 to 83.1) | 70.2% (67.3 to 72.9) |
| Dreem, sleep apnea | the card with an expert | 75.5% (72.9 to 77.9) | 82.8% (80.6 to 84.7) | 60.9% (56.3 to 64.9) |

## 3. Does the guarantee hold?

An attacker who knows the card moves every reading within the limits to the worst side, for 21 amplifier errors, and adds random errors (148 recordings).

|  | Answers | Changed by the attacker |
|---|---|---|
| With the guarantee | 115,708 | **0** |
| Without | 32,293 | 30,928 (96%) |

Forged sheets, checked against the recording:

| What was forged | Sheets | Rejected |
|---|---|---|
| nothing: honest sheets | 148,001 | 0 (0.0%) |
| one reading changed by 2% | 7,051 | 7,041 (99.9%) |
| the sheet of another epoch | 7,052 | 7,052 (100.0%) |
| the sheet of another person | 7,035 | 7,035 (100.0%) |
| another answer | 7,035 | 7,035 (100.0%) |
| another card | 148,001 | 148,001 (100.0%) |

### Disturbed recordings: Boston, new people

Outside of its limits the guarantee says nothing, so this is a test and not a promise. *Sure*: proven for the card; for a network above the line that lets through as many undisturbed answers as the card proves.

| Disturbance | System | All answers right | Kappa | Answers changed | Sure | Right among the sure |
|---|---|---|---|---|---|---|
| none | EEGProof card | 78.9% (75.1 to 81.9) | 0.722 (0.671 to 0.760) | 0.0% (0.0 to 0.0) | 69.1% (62.6 to 74.3) | 88.4% (86.6 to 90.0) |
| none | EEGProof card, guarantee alone | 78.9% (75.1 to 81.9) | 0.722 (0.671 to 0.760) | 0.0% (0.0 to 0.0) | 76.2% (73.7 to 78.5) | 86.6% (83.5 to 89.1) |
| none | EEGProof reader, trained further | 82.1% (79.7 to 84.3) | 0.764 (0.733 to 0.792) | 0.0% (0.0 to 0.0) | 69.1% (65.3 to 72.4) | 90.8% (88.7 to 92.6) |
| none | BrainCodes, trained further | 79.9% (76.7 to 82.8) | 0.736 (0.694 to 0.773) | 0.0% (0.0 to 0.0) | 69.1% (65.1 to 72.7) | 89.3% (86.9 to 91.4) |
| amplifier 20% too low: all channels times 0.8 | EEGProof card | 79.2% (75.7 to 82.1) | 0.724 (0.676 to 0.762) | 5.2% (4.6 to 5.9) | 66.1% (58.1 to 72.8) | 87.8% (85.8 to 89.5) |
| amplifier 20% too low: all channels times 0.8 | EEGProof card, guarantee alone | 79.2% (75.7 to 82.1) | 0.724 (0.676 to 0.762) | 5.2% (4.6 to 5.9) | 77.5% (75.3 to 79.6) | 86.1% (83.1 to 88.5) |
| amplifier 20% too low: all channels times 0.8 | EEGProof reader, trained further | 82.1% (79.6 to 84.3) | 0.763 (0.731 to 0.792) | 3.6% (3.2 to 4.2) | 67.4% (63.5 to 70.8) | 91.3% (89.3 to 92.9) |
| amplifier 20% too low: all channels times 0.8 | BrainCodes, trained further | 79.9% (76.7 to 82.8) | 0.736 (0.694 to 0.773) | 0.1% (0.1 to 0.2) | 69.0% (65.0 to 72.6) | 89.3% (86.9 to 91.4) |
| amplifier 20% too high: all channels times 1.2 | EEGProof card | 77.8% (73.8 to 81.0) | 0.709 (0.656 to 0.748) | 4.6% (4.1 to 5.2) | 65.4% (57.5 to 72.1) | 87.3% (85.2 to 89.1) |
| amplifier 20% too high: all channels times 1.2 | EEGProof card, guarantee alone | 77.8% (73.8 to 81.0) | 0.709 (0.656 to 0.748) | 4.6% (4.1 to 5.2) | 76.5% (73.8 to 79.0) | 85.7% (82.5 to 88.2) |
| amplifier 20% too high: all channels times 1.2 | EEGProof reader, trained further | 81.2% (78.7 to 83.5) | 0.753 (0.721 to 0.782) | 3.1% (2.7 to 3.6) | 70.1% (66.6 to 73.1) | 89.5% (87.2 to 91.6) |
| amplifier 20% too high: all channels times 1.2 | BrainCodes, trained further | 79.9% (76.7 to 82.8) | 0.736 (0.694 to 0.773) | 0.1% (0.1 to 0.2) | 69.1% (65.1 to 72.7) | 89.3% (86.9 to 91.4) |
| amplifier at half: all channels times 0.5 | EEGProof card | 77.0% (73.8 to 79.8) | 0.694 (0.650 to 0.731) | 11.6% (10.0 to 13.2) | 19.6% (10.0 to 30.1) | 81.5% (73.0 to 87.4) |
| amplifier at half: all channels times 0.5 | EEGProof card, guarantee alone | 77.0% (73.8 to 79.8) | 0.694 (0.650 to 0.731) | 11.6% (10.0 to 13.2) | 80.4% (78.8 to 82.1) | 83.2% (80.2 to 85.8) |
| amplifier at half: all channels times 0.5 | EEGProof reader, trained further | 79.6% (76.9 to 82.2) | 0.729 (0.692 to 0.762) | 10.4% (8.6 to 12.4) | 64.8% (60.9 to 68.2) | 90.1% (88.0 to 91.9) |
| amplifier at half: all channels times 0.5 | BrainCodes, trained further | 79.9% (76.6 to 82.8) | 0.736 (0.693 to 0.773) | 0.2% (0.2 to 0.3) | 69.1% (65.1 to 72.6) | 89.3% (86.9 to 91.4) |
| amplifier at double: all channels times 2 | EEGProof card | 74.0% (69.8 to 77.6) | 0.662 (0.609 to 0.706) | 13.0% (11.3 to 14.7) | 17.4% (8.2 to 27.4) | 76.4% (67.7 to 83.2) |
| amplifier at double: all channels times 2 | EEGProof card, guarantee alone | 74.0% (69.8 to 77.6) | 0.662 (0.609 to 0.706) | 13.0% (11.3 to 14.7) | 79.9% (77.5 to 82.1) | 80.6% (76.9 to 83.7) |
| amplifier at double: all channels times 2 | EEGProof reader, trained further | 74.2% (70.9 to 77.0) | 0.668 (0.626 to 0.703) | 14.7% (12.8 to 16.7) | 70.1% (66.7 to 73.0) | 82.0% (79.0 to 84.6) |
| amplifier at double: all channels times 2 | BrainCodes, trained further | 79.9% (76.7 to 82.8) | 0.736 (0.694 to 0.773) | 0.1% (0.0 to 0.1) | 69.1% (65.1 to 72.7) | 89.3% (86.9 to 91.4) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | EEGProof card | 76.0% (71.9 to 79.5) | 0.678 (0.624 to 0.724) | 11.0% (9.3 to 12.9) | 66.0% (59.9 to 71.0) | 86.6% (84.0 to 88.8) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | EEGProof card, guarantee alone | 76.0% (71.9 to 79.5) | 0.678 (0.624 to 0.724) | 11.0% (9.3 to 12.9) | 70.7% (67.5 to 73.8) | 85.2% (81.9 to 88.0) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | EEGProof reader, trained further | 81.2% (78.4 to 83.6) | 0.750 (0.711 to 0.782) | 7.1% (5.7 to 8.6) | 63.6% (59.6 to 67.3) | 91.6% (89.6 to 93.3) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | BrainCodes, trained further | 73.3% (68.8 to 77.4) | 0.646 (0.588 to 0.698) | 17.4% (13.9 to 21.3) | 57.0% (52.1 to 61.6) | 86.1% (83.3 to 88.5) |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | EEGProof card | 54.0% (49.2 to 58.4) | 0.390 (0.340 to 0.438) | 37.6% (33.6 to 41.8) | 0.0% (0.0 to 0.0) | none |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | EEGProof card, guarantee alone | 54.0% (49.2 to 58.4) | 0.390 (0.340 to 0.438) | 37.6% (33.6 to 41.8) | 65.4% (62.5 to 68.2) | 61.3% (55.2 to 67.0) |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | EEGProof reader, trained further | 71.2% (66.8 to 75.1) | 0.607 (0.548 to 0.658) | 25.1% (21.5 to 29.1) | 44.1% (39.9 to 48.2) | 86.2% (81.0 to 90.1) |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | BrainCodes, trained further | 28.5% (24.7 to 32.5) | 0.103 (0.070 to 0.138) | 66.8% (62.4 to 71.1) | 36.0% (31.0 to 41.0) | 54.6% (48.6 to 60.7) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | EEGProof card | 71.0% (66.7 to 74.6) | 0.618 (0.563 to 0.661) | 18.8% (16.8 to 20.7) | 40.4% (31.1 to 49.6) | 86.4% (84.2 to 88.4) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | EEGProof card, guarantee alone | 71.0% (66.7 to 74.6) | 0.618 (0.563 to 0.661) | 18.8% (16.8 to 20.7) | 62.0% (58.8 to 65.2) | 82.4% (78.1 to 85.9) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | EEGProof reader, trained further | 74.1% (71.0 to 76.9) | 0.667 (0.625 to 0.703) | 16.2% (13.9 to 18.5) | 56.1% (52.9 to 59.0) | 86.0% (82.9 to 88.6) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | BrainCodes, trained further | 79.8% (76.5 to 82.6) | 0.734 (0.692 to 0.771) | 1.0% (0.8 to 1.2) | 68.8% (64.8 to 72.4) | 89.1% (86.7 to 91.2) |
| left side lost: the electrodes F3, C3 and O1 record nothing | EEGProof card | 77.7% (74.7 to 80.3) | 0.708 (0.669 to 0.741) | 8.1% (5.9 to 11.1) | 66.0% (59.6 to 71.4) | 87.3% (85.3 to 89.0) |
| left side lost: the electrodes F3, C3 and O1 record nothing | EEGProof card, guarantee alone | 77.7% (74.7 to 80.3) | 0.708 (0.669 to 0.741) | 8.1% (5.9 to 11.1) | 74.7% (72.3 to 77.0) | 85.8% (83.0 to 88.2) |
| left side lost: the electrodes F3, C3 and O1 record nothing | EEGProof reader, trained further | 81.7% (79.2 to 84.0) | 0.759 (0.727 to 0.788) | 2.9% (2.4 to 3.4) | 68.2% (65.1 to 71.1) | 91.1% (89.0 to 92.8) |
| left side lost: the electrodes F3, C3 and O1 record nothing | BrainCodes, trained further | 79.6% (76.7 to 82.3) | 0.731 (0.692 to 0.766) | 6.7% (4.7 to 9.3) | 65.4% (61.6 to 69.0) | 89.7% (87.4 to 91.6) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | EEGProof card | 77.3% (74.1 to 80.1) | 0.699 (0.655 to 0.736) | 11.9% (10.5 to 13.6) | 17.4% (13.5 to 21.5) | 85.2% (83.1 to 87.4) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | EEGProof card, guarantee alone | 77.3% (74.1 to 80.1) | 0.699 (0.655 to 0.736) | 11.9% (10.5 to 13.6) | 77.0% (74.8 to 79.1) | 84.2% (81.3 to 86.7) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | EEGProof reader, trained further | 77.8% (74.0 to 81.2) | 0.705 (0.652 to 0.748) | 11.4% (9.1 to 14.3) | 63.2% (59.6 to 66.4) | 88.6% (85.7 to 91.0) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | BrainCodes, trained further | 63.4% (59.2 to 67.5) | 0.507 (0.457 to 0.556) | 29.8% (25.8 to 34.1) | 62.0% (57.9 to 65.8) | 72.8% (67.8 to 77.4) |

Answers with a guarantee that changed when the amplifier was off by 20%: 0.

### Disturbed recordings: The Hague

Outside of its limits the guarantee says nothing, so this is a test and not a promise. *Sure*: proven for the card; for a network above the line that lets through as many undisturbed answers as the card proves.

| Disturbance | System | All answers right | Kappa | Answers changed | Sure | Right among the sure |
|---|---|---|---|---|---|---|
| none | EEGProof card | 75.1% (70.8 to 78.7) | 0.671 (0.617 to 0.716) | 0.0% (0.0 to 0.0) | 62.2% (53.4 to 69.7) | 85.7% (83.6 to 87.7) |
| none | EEGProof card, guarantee alone | 75.1% (70.8 to 78.7) | 0.671 (0.617 to 0.716) | 0.0% (0.0 to 0.0) | 73.8% (70.7 to 76.5) | 83.3% (79.7 to 86.3) |
| none | EEGProof reader, trained further | 78.8% (76.1 to 81.3) | 0.722 (0.687 to 0.753) | 0.0% (0.0 to 0.0) | 62.2% (58.3 to 65.5) | 90.4% (87.6 to 92.6) |
| none | BrainCodes, trained further | 74.3% (70.0 to 77.8) | 0.662 (0.607 to 0.707) | 0.0% (0.0 to 0.0) | 62.2% (58.0 to 65.9) | 86.6% (82.9 to 89.5) |
| amplifier 20% too low: all channels times 0.8 | EEGProof card | 73.5% (69.3 to 77.0) | 0.649 (0.596 to 0.693) | 6.2% (5.4 to 7.1) | 58.5% (48.7 to 67.1) | 82.7% (80.5 to 84.8) |
| amplifier 20% too low: all channels times 0.8 | EEGProof card, guarantee alone | 73.5% (69.3 to 77.0) | 0.649 (0.596 to 0.693) | 6.2% (5.4 to 7.1) | 73.9% (70.9 to 76.5) | 81.1% (77.4 to 84.1) |
| amplifier 20% too low: all channels times 0.8 | EEGProof reader, trained further | 77.0% (74.3 to 79.5) | 0.698 (0.663 to 0.729) | 5.0% (4.0 to 6.5) | 60.9% (57.1 to 64.1) | 88.6% (85.8 to 90.8) |
| amplifier 20% too low: all channels times 0.8 | BrainCodes, trained further | 74.3% (70.0 to 77.8) | 0.662 (0.607 to 0.706) | 0.3% (0.2 to 0.3) | 62.1% (58.0 to 65.8) | 86.6% (82.9 to 89.5) |
| amplifier 20% too high: all channels times 1.2 | EEGProof card | 75.5% (71.0 to 79.1) | 0.676 (0.621 to 0.722) | 4.8% (4.2 to 5.4) | 58.2% (49.0 to 66.4) | 86.8% (84.7 to 88.8) |
| amplifier 20% too high: all channels times 1.2 | EEGProof card, guarantee alone | 75.5% (71.0 to 79.1) | 0.676 (0.621 to 0.722) | 4.8% (4.2 to 5.4) | 74.3% (71.3 to 76.9) | 84.1% (80.4 to 87.2) |
| amplifier 20% too high: all channels times 1.2 | EEGProof reader, trained further | 79.6% (76.7 to 82.2) | 0.733 (0.696 to 0.766) | 4.4% (3.8 to 5.2) | 62.8% (58.8 to 66.0) | 90.8% (87.9 to 93.2) |
| amplifier 20% too high: all channels times 1.2 | BrainCodes, trained further | 74.2% (69.9 to 77.8) | 0.662 (0.607 to 0.706) | 0.2% (0.2 to 0.3) | 62.2% (58.0 to 65.9) | 86.6% (82.9 to 89.5) |
| amplifier at half: all channels times 0.5 | EEGProof card | 68.8% (64.7 to 72.2) | 0.585 (0.533 to 0.629) | 15.9% (14.0 to 17.9) | 17.3% (8.2 to 27.3) | 77.5% (73.7 to 81.2) |
| amplifier at half: all channels times 0.5 | EEGProof card, guarantee alone | 68.8% (64.7 to 72.2) | 0.585 (0.533 to 0.629) | 15.9% (14.0 to 17.9) | 76.4% (73.8 to 78.6) | 75.1% (71.0 to 78.6) |
| amplifier at half: all channels times 0.5 | EEGProof reader, trained further | 72.2% (69.5 to 74.6) | 0.634 (0.599 to 0.666) | 13.2% (11.1 to 16.1) | 58.8% (55.7 to 61.6) | 82.8% (79.8 to 85.5) |
| amplifier at half: all channels times 0.5 | BrainCodes, trained further | 74.3% (70.0 to 77.8) | 0.662 (0.607 to 0.707) | 0.4% (0.3 to 0.4) | 62.2% (58.1 to 66.0) | 86.6% (82.9 to 89.5) |
| amplifier at double: all channels times 2 | EEGProof card | 74.8% (70.3 to 78.4) | 0.670 (0.615 to 0.714) | 12.3% (10.8 to 14.1) | 8.9% (2.0 to 16.6) | 88.3% (82.1 to 94.8) |
| amplifier at double: all channels times 2 | EEGProof card, guarantee alone | 74.8% (70.3 to 78.4) | 0.670 (0.615 to 0.714) | 12.3% (10.8 to 14.1) | 75.9% (73.3 to 78.3) | 83.0% (78.6 to 86.2) |
| amplifier at double: all channels times 2 | EEGProof reader, trained further | 74.1% (71.0 to 77.2) | 0.664 (0.623 to 0.702) | 19.3% (17.5 to 21.2) | 60.9% (56.1 to 65.2) | 85.8% (81.8 to 89.0) |
| amplifier at double: all channels times 2 | BrainCodes, trained further | 74.3% (70.0 to 77.8) | 0.662 (0.607 to 0.707) | 0.0% (0.0 to 0.0) | 62.2% (58.0 to 65.9) | 86.6% (82.9 to 89.5) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | EEGProof card | 72.2% (67.9 to 75.6) | 0.627 (0.572 to 0.671) | 11.9% (10.1 to 13.9) | 59.7% (51.2 to 66.8) | 83.7% (81.6 to 85.6) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | EEGProof card, guarantee alone | 72.2% (67.9 to 75.6) | 0.627 (0.572 to 0.671) | 11.9% (10.1 to 13.9) | 70.8% (68.2 to 73.4) | 80.8% (76.8 to 84.1) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | EEGProof reader, trained further | 74.8% (71.8 to 77.4) | 0.667 (0.628 to 0.702) | 9.1% (7.7 to 10.7) | 55.2% (51.0 to 58.7) | 88.4% (85.4 to 91.0) |
| noise 5 µV: white noise with 5 µV (standard deviation) on all channels | BrainCodes, trained further | 64.1% (59.3 to 68.2) | 0.532 (0.471 to 0.583) | 19.0% (15.8 to 22.8) | 52.7% (48.3 to 56.9) | 77.8% (73.6 to 81.1) |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | EEGProof card | 54.3% (49.5 to 58.6) | 0.399 (0.343 to 0.451) | 38.7% (34.5 to 43.2) | 0.0% (0.0 to 0.0) | none |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | EEGProof card, guarantee alone | 54.3% (49.5 to 58.6) | 0.399 (0.343 to 0.451) | 38.7% (34.5 to 43.2) | 60.0% (57.0 to 62.9) | 61.3% (54.1 to 67.7) |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | EEGProof reader, trained further | 61.2% (57.5 to 64.5) | 0.480 (0.432 to 0.523) | 27.7% (24.5 to 31.1) | 36.4% (31.3 to 41.3) | 78.3% (74.6 to 81.4) |
| noise 15 µV: white noise with 15 µV (standard deviation) on all channels | BrainCodes, trained further | 27.6% (23.3 to 32.1) | 0.118 (0.077 to 0.163) | 70.4% (65.0 to 75.3) | 33.0% (28.2 to 38.0) | 51.8% (43.7 to 59.1) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | EEGProof card | 71.4% (66.8 to 75.2) | 0.625 (0.570 to 0.672) | 18.8% (17.1 to 20.6) | 18.3% (10.0 to 27.1) | 87.1% (82.3 to 91.5) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | EEGProof card, guarantee alone | 71.4% (66.8 to 75.2) | 0.625 (0.570 to 0.672) | 18.8% (17.1 to 20.6) | 57.9% (54.3 to 61.5) | 83.2% (78.8 to 86.8) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | EEGProof reader, trained further | 70.4% (66.2 to 74.2) | 0.621 (0.569 to 0.667) | 16.2% (13.6 to 19.0) | 48.3% (44.9 to 51.5) | 83.5% (78.5 to 87.7) |
| sweat: slow waves below 0.4 Hz with 50 µV (standard deviation) on all brain and eye channels | BrainCodes, trained further | 74.3% (70.0 to 77.8) | 0.663 (0.608 to 0.708) | 1.5% (1.3 to 1.7) | 61.8% (57.6 to 65.4) | 86.8% (83.0 to 89.7) |
| left side lost: the electrodes F3, C3 and O1 record nothing | EEGProof card | 74.2% (69.5 to 77.9) | 0.659 (0.600 to 0.706) | 3.7% (2.6 to 5.1) | 61.3% (52.7 to 68.7) | 85.4% (83.3 to 87.3) |
| left side lost: the electrodes F3, C3 and O1 record nothing | EEGProof card, guarantee alone | 74.2% (69.5 to 77.9) | 0.659 (0.600 to 0.706) | 3.7% (2.6 to 5.1) | 73.2% (70.0 to 76.0) | 82.7% (78.9 to 85.9) |
| left side lost: the electrodes F3, C3 and O1 record nothing | EEGProof reader, trained further | 77.6% (74.8 to 80.2) | 0.707 (0.671 to 0.740) | 4.3% (3.1 to 5.8) | 59.9% (55.4 to 63.6) | 89.9% (87.1 to 92.1) |
| left side lost: the electrodes F3, C3 and O1 record nothing | BrainCodes, trained further | 72.5% (67.8 to 76.4) | 0.638 (0.578 to 0.687) | 5.8% (4.4 to 7.6) | 60.3% (55.7 to 64.4) | 85.7% (81.9 to 88.7) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | EEGProof card | 70.0% (65.8 to 73.7) | 0.604 (0.550 to 0.649) | 12.7% (10.9 to 14.6) | 8.9% (5.6 to 12.6) | 76.6% (70.2 to 81.4) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | EEGProof card, guarantee alone | 70.0% (65.8 to 73.7) | 0.604 (0.550 to 0.649) | 12.7% (10.9 to 14.6) | 74.9% (72.0 to 77.4) | 76.6% (72.8 to 80.0) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | EEGProof reader, trained further | 70.8% (67.6 to 73.6) | 0.613 (0.573 to 0.648) | 16.3% (13.2 to 19.9) | 54.9% (51.1 to 58.3) | 84.4% (81.0 to 87.1) |
| loose contact: every channel is lost for 10 of every 60 seconds, each at other times | BrainCodes, trained further | 51.4% (46.8 to 55.5) | 0.359 (0.308 to 0.406) | 41.8% (38.5 to 45.2) | 60.5% (56.9 to 64.2) | 58.5% (51.5 to 64.8) |

Answers with a guarantee that changed when the amplifier was off by 20%: 0.

## 4. Does the proof point at the right place?

Eight nights in which two experts marked every spindle in ten pieces of three minutes. When a spindle reading is among the six strongest reasons for N2, is there a marked spindle in the two seconds with the largest reading?

| Marked by | Epochs | The card's proof | The reader (most important place) | A place at random |
|---|---|---|---|---|
| one expert | 67 | 89.5% (77.5 to 97.7) | 52.2% (45.3 to 57.7) | 22.6% (19.8 to 25.2) |
| both experts | 67 | 79.1% (56.5 to 93.0) | 37.3% (26.3 to 43.8) | 14.6% (10.8 to 17.4) |

Finding all marked places (area under the curve, 0.5 is guessing): spindle reading in microvolts 0.91, spindle share of the height 0.78, reader, hiding each place 0.58. The second expert marked 80% of the places that the first one marked.

## 5. The same ruler for other questions

### Newborns: how badly is the brain affected?

169 hours of 53 babies, four grades, cross-validation over babies. The babies had never been looked at before this run.

| Input | Balanced accuracy | Accuracy | At most one grade off |
|---|---|---|---|
| ruler | 66.4% (58.1 to 75.3) | 77.7% (70.0 to 85.1) | 97.6% |
| ruler without microvolts | 61.2% (52.2 to 70.3) | 68.8% (60.9 to 76.7) | 94.5% |
| points card | 67.1% (57.1 to 78.3) | 80.9% (73.9 to 87.5) | 98.8% |
| BrainCodes | 44.0% (35.6 to 52.3) | 62.3% (54.0 to 70.9) | 94.1% |
| BrainCodes and loudness | 47.4% (37.8 to 56.0) | 63.5% (55.2 to 72.1) | 94.3% |

| Difference in balanced accuracy (points) |  | p |
|---|---|---|
| ruler - ruler without microvolts | +5.2 (-2.3 to +12.8) | 0.154 |
| ruler - BrainCodes | +22.5 (+13.2 to +31.5) | < 0.001 |
| BrainCodes and loudness - BrainCodes | +3.5 (+0.0 to +8.1) | 0.052 |
| points card - BrainCodes | +23.2 (+13.1 to +35.5) | < 0.001 |

The points card for newborns gives a guarantee for 58% of the hours; 88% of those are right, and 71% of the others.

### Mental arithmetic, a test from the BrainCodes paper

1,707 windows of five seconds from 36 people. The same classifier (logistic regression) for both. This dataset was already used while the ruler was designed.

| Balanced accuracy | Ruler | BrainCodes, frozen | Difference (points) |
|---|---|---|---|
| published split (4 test people) | 71.2% (64.2 to 76.4) | 75.3% (68.8 to 83.0) | -4.2 (-13.2 to +4.9) |
| every person tested once | 67.9% (63.1 to 72.8) | 69.1% (63.5 to 74.6) | -1.1 (-7.2 to +4.8) |

The paper reports 74.3% with frozen weights and 77.2% after training all weights further on the published split.

## 6. How many labelled nights are needed?

Cohen's kappa.

Boston, new people:

| Labelled nights | 10 | 30 | 100 | 300 | 794 |
|---|---|---|---|---|---|
| EEGProof card | 0.614 (0.586 to 0.639) | 0.667 (0.638 to 0.692) | 0.699 (0.669 to 0.724) | 0.715 (0.684 to 0.740) | 0.719 (0.688 to 0.743) |
| EEGProof card taught by the reader | 0.677 (0.645 to 0.705) | 0.698 (0.668 to 0.722) | 0.709 (0.678 to 0.735) | 0.714 (0.683 to 0.739) |  |
| EEGProof reader, trained further | 0.666 (0.637 to 0.691) | 0.705 (0.679 to 0.728) | 0.751 (0.725 to 0.772) | 0.752 (0.725 to 0.775) | 0.756 (0.728 to 0.778) |
| EEGProof reader, frozen | 0.589 (0.555 to 0.619) | 0.649 (0.615 to 0.678) | 0.690 (0.654 to 0.720) | 0.710 (0.678 to 0.736) | 0.718 (0.688 to 0.743) |
| BrainCodes, frozen | 0.522 (0.489 to 0.553) | 0.601 (0.569 to 0.630) | 0.658 (0.626 to 0.686) | 0.666 (0.635 to 0.693) | 0.674 (0.642 to 0.702) |
| BrainCodes, trained further |  |  |  |  | 0.734 (0.704 to 0.759) |

The Hague:

| Labelled nights | 10 | 30 | 100 | 300 | 794 |
|---|---|---|---|---|---|
| EEGProof card | 0.596 (0.575 to 0.616) | 0.658 (0.637 to 0.678) | 0.681 (0.659 to 0.700) | 0.693 (0.672 to 0.712) | 0.707 (0.687 to 0.725) |
| EEGProof card taught by the reader | 0.675 (0.654 to 0.694) | 0.683 (0.663 to 0.702) | 0.696 (0.675 to 0.715) | 0.703 (0.682 to 0.722) |  |
| EEGProof reader, trained further | 0.662 (0.641 to 0.682) | 0.703 (0.684 to 0.721) | 0.722 (0.702 to 0.740) | 0.735 (0.716 to 0.752) | 0.745 (0.728 to 0.761) |
| EEGProof reader, frozen | 0.585 (0.560 to 0.608) | 0.650 (0.627 to 0.670) | 0.682 (0.659 to 0.703) | 0.700 (0.677 to 0.720) | 0.707 (0.688 to 0.725) |
| BrainCodes, frozen | 0.424 (0.397 to 0.450) | 0.452 (0.425 to 0.479) | 0.386 (0.360 to 0.412) | 0.437 (0.408 to 0.465) | 0.582 (0.553 to 0.610) |
| BrainCodes, trained further |  |  |  |  | 0.705 (0.684 to 0.724) |

## 7. Speed and size

One core of an INTEL(R) XEON(R) GOLD 6526Y, one night of eight hours.

|  | Seconds |
|---|---|
| card: read the night and answer | 2.1 |
| card: work out the guarantee | 1.0 |
| reader | 28.6 |
| BrainCodes | 359.1 |

|  | Numbers |
|---|---|
| card (whole numbers) | 5,595 |
| reader | 6,260,679 |
| BrainCodes | 6,182,983 |

The card is a file of 28.4 kB.

## The points cards

| Card | Learned from | Smoothness | Lines | Kappa on validation nights | Fingerprint |
|---|---|---|---|---|---|
| full | the reader's opinion | 0.01 | 100 | 0.719 | `a37ba6de54be` |
| no eye | the reader's opinion | 0.01 | 100 | 0.704 | `574e54db4feb` |
| front | the reader's opinion | 0.01 | 99 | 0.685 | `7be79bc6366f` |
| pairs | the reader's opinion | 0.01 | 100 | 0.692 | `4db44abb067c` |
| front pair | the reader's opinion | 0.01 | 63 | 0.663 | `c1f8c61539b4` |
| full, no microvolts | the reader's opinion | 0.01 | 100 | 0.711 | `9a483473b91a` |
| no eye, no microvolts | the reader's opinion | 0.01 | 100 | 0.698 | `479e7e2c6b81` |
| front, no microvolts | the reader's opinion | 0.01 | 63 | 0.676 | `7ac4cd42b65d` |
| head only | the reader's opinion | 0.01 | 100 | 0.704 | `3323a73efe47` |

## The computer

|  |  |
|---|---|
| GPU | NVIDIA L40S |
| CPU cores used | 8 |
| Python | 3.13.0 |
| PyTorch | 2.16.0+cu132 |
| NumPy | 2.6.0 |
| Code fingerprint | f3086a2dc3 |
| Hours | 7.8 |
| Code fingerprint of the labels, tables and figures | d5fda688d3 |

## The data

| Dataset | License |
|---|---|
| [PhysioNet/CinC Challenge 2018 (Boston, USA)](https://physionet.org/content/challenge-2018/1.0.0/) | ODC-BY 1.0 |
| [HMC Sleep Staging Database (The Hague, Netherlands)](https://physionet.org/content/hmc-sleep-staging/1.1/) | CC BY 4.0 |
| [BOAS (Zaragoza, Spain)](https://openneuro.org/datasets/ds005555) | CC0 |
| [Dreem Open Datasets (France and USA)](https://zenodo.org/records/15900394) | MIT |
| [Sleep-EDF Expanded, cassette part (Leiden, Netherlands)](https://physionet.org/content/sleep-edfx/1.0.0/) | ODC-BY 1.0 |
| [prefSLEEP-8 (home recordings)](https://zenodo.org/records/22975566) | CC BY 4.0 |
| [Neonatal EEG graded for background abnormalities (Cork, Ireland)](https://zenodo.org/records/7477575) | CC BY 4.0 |
| [EEG During Mental Arithmetic Tasks (Kyiv, Ukraine)](https://physionet.org/content/eegmat/1.0.0/) | ODC-BY 1.0 |
