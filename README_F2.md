# F2 – Spectral Feature Extraction

## 1. Overview

F2 implements the spectral feature extraction stage of the Biosignal project.

Its purpose is to analyse EEG signals in the frequency domain and extract features that describe the distribution of signal power across different frequency bands.

F2 builds on the output of the previous processing stage (F1).

## 2. Frequency Bands

The spectral analysis uses five standard EEG frequency bands:

| Band | Frequency range |
|---|---:|
| Delta | 1–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | 30–45 Hz |

## 3. Extracted Features

The F2 pipeline produces spectral features for each analysed EEG window.

The extracted features include:

- Absolute band power.
- Relative band power.
- Spectral features defined by the project's feature extraction interface.

Relative power expresses the contribution of a frequency band to the total power in the analysed frequency range.

The implementation produces **40 spectral features**, including **20 relative-power features**.

## 4. Configuration

The frequency bands and related settings are defined in:

`configs/default.yaml`

The configured frequency bands are:

```yaml
features:
  bands:
    delta: [1, 4]
    theta: [4, 8]
    alpha: [8, 13]
    beta: [13, 30]
    gamma: [30, 45]