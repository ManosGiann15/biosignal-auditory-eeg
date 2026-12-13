# F8: physiological sanity check of the real features

Reproduce with `python -m scripts.check_physiology` (after `python -m src.features.build`).
Data: 240 recordings, 20 subjects, 4 s windows with 50 % overlap, EMD off, no rest normalisation.
The checks are descriptive. Significance testing belongs to F9.

## 1. Alpha with eyes closed vs open

Alpha rises when the eyes close in most subjects, on all four channels.

| Channel | Subjects with higher absolute alpha | Subjects with higher relative alpha | Median closed/open power ratio |
|---|---|---|---|
| T7 | 15/20 | 17/20 | 1.46 |
| F8 | 15/20 | 18/20 | 1.35 |
| Cz | 17/20 | 16/20 | 1.78 |
| P4 | 16/20 | 16/20 | 1.73 |

This is the expected alpha reactivity, and it is larger at Cz and P4 than at T7 and F8.
A few subjects show no rise or a decrease.

![Relative alpha power per subject, eyes open vs closed](figures/alpha_eyes.png)

*Relative alpha power per subject (one line each), eyes open vs closed.*

## 2. Muscle noise and eye movements

**Muscle.** Relative gamma is higher at T7/F8 than at Cz/P4 in 18 of 20 subjects
(during music about 0.09-0.10 vs 0.06-0.07). This fits muscle activity from nearby
scalp and jaw muscles, but gamma power alone cannot separate muscle from brain activity.

Windows with gamma power above 4 times the subject's median for that channel:

| Channel | Rest, eyes open | Rest, eyes closed | In-ear | Bone |
|---|---|---|---|---|
| T7 | 2.6 % | 0.3 % | 2.3 % | 3.3 % |
| F8 | 6.5 % | 0.6 % | 2.7 % | 4.9 % |

**Eyes.** At F8, 9.8 % of eyes-open windows have excess kurtosis above 5, against 1.0 %
with eyes closed; the other channels stay near 1 %. Relative delta at F8 is also higher
with eyes open (0.32 vs 0.26). Both fit blinks and eye movements.

No windows are removed. Gamma at T7/F8 and delta/kurtosis at F8 should be interpreted
with caution, especially if a classifier relies on them (check in M7).

## 3. Device artefact: bone conduction vs in-ear

Spectra were computed on detrended, otherwise unfiltered signals up to 100 Hz, and
compared within each subject.

- Median bone minus in-ear differences are at most 0.26 dB in every channel and band,
  and between 6 and 13 of 20 subjects are higher with bone conduction.
- At F8 the group spectra look higher with bone conduction between about 13 and 45 Hz.
  That figure compares the two group medians. The paired differences are small and not
  consistent (13-30 Hz: 13/20 subjects; 30-45 Hz: 10/20), so it is not a general effect.
- Narrow peaks near 10 Hz are the alpha rhythm. A small peak near 66.7 Hz appears with
  both conduction methods (cause unknown). The 50 Hz mains peak appears with both.
  Both lie above the 45 Hz cut-off of the preprocessing.

No interference specific to the bone-conduction device was detected.

![Median spectra, bone conduction vs in-ear](figures/bone_vs_inear_spectra.png)

*Median spectra across subjects, in-ear (solid) and bone conduction (dashed). The grey area
lies above the 45 Hz cut-off of the preprocessing.*

## Limitations

- Bone conduction was always recorded after in-ear, so conduction method is confounded
  with time (fatigue, drowsiness, electrode drift).
- Sampling at 200 Hz does not allow interference above 100 Hz to be identified.
- Spectral averages can miss brief or subject-specific interference.
- The muscle and kurtosis thresholds are practical choices, not validated detectors.
