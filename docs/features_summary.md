# EEG Features — F1 Summary

## Purpose
Define the EEG measurements that the Biosignal project will calculate from each 4-second window. The detailed formulas, parameters, column names and caveats are documented in `features.md`.

## Signal setup
- Sampling frequency: 200 Hz
- Signal units: µV
- Channels: T7, F8, Cz, P4
- Window: 4 seconds, 50% overlap
- Spectral range: 1–45 Hz
- Frequency bands: Delta (1–4), Theta (4–8), Alpha (8–13), Beta (13–30), Gamma (30–45) Hz

## Feature families

| Family | What it describes | Number |
|---|---|---:|
| Absolute band power (`abspower`) | EEG power within each frequency band | 20 |
| Relative band power (`relpower`) | Proportion of total power in each band | 20 |
| Spectral ratios (`ratio`) | Theta/Beta, Theta/Alpha and Alpha/Beta power ratios | 12 |
| Spectral entropy (`entropy`) | How evenly power is distributed across frequencies | 4 |
| Hjorth parameters (`hjorth`) | Activity, mobility and complexity of the signal | 12 |
| Statistical features (`stats`) | Standard deviation, skewness and kurtosis | 12 |
| Coherence (`coh`) | Frequency-specific relationship between channel pairs | 30 |
| Phase-locking value (`plv`) | Consistency of phase difference between channel pairs | 30 |
| Weighted phase-lag index (`wpli`) | Phase-lag relationship between channel pairs | 30 |
| **Total** | **9 feature families** | **170** |

## Output table
Each row represents one EEG window. The first five columns identify the data:
`subject`, `experiment`, `condition`, `session`, `window`.

Feature columns follow:
`family__location__detail`

The project defines six channel pairs:
T7-F8, T7-Cz, T7-P4, F8-Cz, F8-P4, Cz-P4.

## Implementation notes
- Calculate features independently for each EEG window.
- Keep channel order, pair order, frequency bands and column names consistent with `INTERFACES.md`.
- Handle zero denominators, zero variance and logarithms safely so the output contains no NaN or infinity.
- Validate calculations with synthetic signals.
- Some implementation details (for example Welch settings, filter settings and exact numerical safeguards) are proposed in `features.md` and still require team confirmation.

## Detailed reference
See [`features.md`](features.md) for formulas, examples, interpretation and caveats for every feature family.
