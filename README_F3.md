@'
# F3 – Band Ratios and Spectral Entropy

## Overview

F3 implements additional EEG spectral features based on the frequency-band power extracted in F2.

The module calculates three spectral power ratios and normalized spectral entropy independently for each EEG channel.

## Extracted Features

Four features are extracted per EEG channel:

1. Theta/Beta Ratio (TBR)
2. Theta/Alpha Ratio (TAR)
3. Alpha/Beta Ratio (ABR)
4. Normalized Spectral Entropy

### 1. Theta/Beta Ratio

Measures the relationship between theta and beta band power.

Formula:

TBR = Theta Power / Beta Power

### 2. Theta/Alpha Ratio

Measures the relationship between theta and alpha band power.

Formula:

TAR = Theta Power / Alpha Power

### 3. Alpha/Beta Ratio

Measures the relationship between alpha and beta band power.

Formula:

ABR = Alpha Power / Beta Power

### 4. Normalized Spectral Entropy

Measures the distribution of spectral power across frequency bins.

Spectral entropy is calculated using Shannon entropy and normalized to the interval [0, 1].

A lower value indicates a more concentrated spectral distribution, while a higher value indicates a more uniform distribution.

## EEG Channels

All four features are calculated independently for each of the four EEG channels.

Total extracted features: 16.

## Frequency Bands

The frequency bands follow the F2 configuration:

| Band | Frequency Range |
|---|---|
| Delta | 1–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | 30–45 Hz |

## Validation

The F3 implementation is evaluated using synthetic EEG signals.

Expected validation cases include:

- A 10 Hz sinusoidal signal.
- White noise.
- A two-frequency signal with a known band-power relationship.

Validation checks include:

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