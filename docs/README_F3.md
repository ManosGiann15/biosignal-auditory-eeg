# F3 – Spectral Ratios and Spectral Entropy

## Overview

F3 extracts spectral ratios and spectral entropy from EEG signals.

It uses the same recordings, channels, sampling frequency, window size and
window overlap as F2 to ensure consistency between the two feature sets.

## Configuration

The implementation reuses the configuration defined in F2:

- Sampling frequency: 200 Hz
- Window duration: 4 seconds
- Window size: 800 samples
- Step size: 400 samples (50% overlap)
- EEG channels: T7, F8, Cz, P4

## Spectral power ratios

Three spectral power ratios are calculated for each EEG channel:

| Feature | Definition |
|---|---|
| Theta/Beta | Theta power / Beta power |
| Theta/Alpha | Theta power / Alpha power |
| Alpha/Beta | Alpha power / Beta power |

Band powers are calculated using the frequency bands defined in F2.

The ratios are calculated independently for each channel.

An epsilon value (1e-30) is used to avoid division by zero when the
denominator is zero. When both numerator and denominator are zero,
the resulting ratio is set to zero.

## Spectral entropy

Spectral entropy measures how the power spectrum is distributed across
frequencies.

The implementation:

1. Uses the frequency range from 1 to 45 Hz.
2. Normalizes the PSD values to obtain a probability distribution.
3. Calculates Shannon entropy.
4. Normalizes the result by the logarithm of the number of frequency bins.

The resulting entropy values are between 0 and 1.

- Values closer to 0 indicate a more concentrated power spectrum.
- Values closer to 1 indicate a more distributed power spectrum.

## Output features

F3 generates 16 numerical features per EEG window:

- 3 spectral ratios × 4 channels = 12 features.
- 1 spectral entropy × 4 channels = 4 features.

Feature names follow these conventions:

- `ratio__CHANNEL__theta_beta`
- `ratio__CHANNEL__theta_alpha`
- `ratio__CHANNEL__alpha_beta`
- `entropy__CHANNEL`

The output also includes the same five metadata columns as F2:

- `subject`
- `experiment`
- `condition`
- `session`
- `window`

Therefore, the output contains 21 columns in total.

## Output file

The generated feature table is saved to:

`results/features_f3.parquet`

## Execution

Run the module from the repository root:

```bash
python -m src.features.spectral_ratios
```

## Validation

The implementation was checked using:

- Python syntax compilation.
- A synthetic 10 Hz sinusoidal signal.
- Full execution on 240 recordings.
- Comparison with the F2 output.
- Numerical validation of all F3 features.

### Validation results

| Check | Result |
|---|---:|
| Recordings processed | 240 |
| EEG windows | 14,234 |
| Metadata columns | 5 |
| Feature columns | 16 |
| Total columns | 21 |
| F2 and F3 row counts match | Yes |
| F2 and F3 metadata match | Yes |
| NaN values | 0 |
| Infinite values | 0 |
| Ratios above 1e6 | 0 |
| Negative ratios | 0 |
| Entropy values outside [0, 1] | 0 |

<<<<<<< HEAD
The numerical validation was performed on the generated dataset.
=======
- Correct calculation of spectral ratios.
- Normalized spectral entropy within [0, 1].
- Low entropy for concentrated spectral distributions.
- High entropy for approximately uniform spectral distributions.
- Independent processing of EEG channels.
- Handling of invalid or zero-power denominators.
- No unexpected NaN or infinite feature values.

## Implementation

Source file: `src/features/spectral_ratios.py`

F3 builds on the spectral feature extraction framework established in F2.

## Status

F3 – Band Ratios and Spectral Entropy

Documentation created. Implementation and validation status are tracked separately.
'@ | Set-Content README_F3.md -Encoding UTF8
>>>>>>> origin/main
