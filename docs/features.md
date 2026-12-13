# EEG Feature Dictionary

## 1. Purpose and conventions

This document defines the EEG features used by the Biosignal project.
It specifies the mathematical meaning, parameters, column names and
interpretation of every feature family.

### Signal conventions

- Sampling frequency: 200 Hz.
- Signal units: microvolts (µV).
- Channels, in fixed order: T7, F8, Cz, P4.
- Channel pairs, in fixed order:
  T7-F8, T7-Cz, T7-P4, F8-Cz, F8-P4, Cz-P4.
- Window duration: 4 seconds.
- Window overlap: 50%.
- Frequency range used for spectral features: 1–45 Hz.

### Frequency bands

| Band | Frequency range |
|---|---:|
| Delta | 1–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | 30–45 Hz |

Band limits are defined by the project configuration. The implementation
must use a consistent convention for frequency bins at shared boundaries
so that a bin is not counted twice.

### Column naming convention

Every feature column follows this format:

`family__location__detail`

- `family`: feature family.
- `location`: EEG channel or channel pair.
- `detail`: band or specific measurement.

The first five columns of the feature table are identifiers:
`subject`, `experiment`, `condition`, `session`, `window`.

Feature columns must contain finite numerical values. Undefined results
must be handled consistently, without NaN or infinity.

---

## 2. Spectral power features

### 2.1 Absolute band power (`abspower`)

**Formula**

First, estimate the Power Spectral Density (PSD), Pxx(f), using
Welch's method (`scipy.signal.welch`).

For a frequency band from f_low to f_high:

`BandPower = integral(Pxx(f), f_low, f_high)`

The stored feature is:

`abspower = log10(BandPower)`

Numerical integration is performed over the PSD frequency bins.

**Parameters**

- PSD estimation: Welch's method.
- Frequency bands: delta, theta, alpha, beta, gamma.
- Sampling frequency: 200 Hz.
- PSD units: µV²/Hz.
- Integrated power units: µV².

**Column names**

`abspower__{channel}__{band}`

Examples:
- `abspower__T7__delta`
- `abspower__Cz__alpha`
- `abspower__P4__gamma`

**What it measures**

Absolute power measures the amount of EEG signal energy within a
specific frequency band. The logarithm reduces the large dynamic
range of power values.

**Caveats**

- Power depends on signal amplitude and recording conditions.
- Logarithms require positive power; zero or invalid values must be
  handled using a consistent numerical safeguard.
- The PSD method and its parameters must remain consistent across
  recordings.

**Number of features:** 4 channels × 5 bands = 20.

### 2.2 Relative band power (`relpower`)

**Formula**

`RelativePower(band) = BandPower(band) / TotalPower`

where TotalPower is the sum/integral of spectral power over 1–45 Hz.

**Parameters**

- Same PSD estimation and frequency bands as absolute power.
- Total power is calculated over 1–45 Hz.

**Column names**

`relpower__{channel}__{band}`

Examples:
- `relpower__T7__theta`
- `relpower__F8__beta`

**What it measures**

Relative power describes the proportion of the total EEG power
contributed by a particular frequency band.

**Caveats**

- Values should be between 0 and 1.
- Relative power depends on the total power used as its denominator.
- A zero total power value requires numerical safeguarding.

**Number of features:** 4 channels × 5 bands = 20.

---

## 3. Spectral ratio features (`ratio`)

**Formula**

Three ratios are calculated using linear band-power values:

- Theta/Beta = Theta power / Beta power
- Theta/Alpha = Theta power / Alpha power
- Alpha/Beta = Alpha power / Beta power

**Parameters**

- Bands: theta, alpha and beta.
- Power values are calculated before the logarithmic transformation
  used by `abspower`.
- A numerical safeguard is required when the denominator is zero
  or extremely small.

**Column names**

`ratio__{channel}__{ratio_name}`

Examples:
- `ratio__T7__theta_beta`
- `ratio__Cz__theta_alpha`
- `ratio__P4__alpha_beta`

**What it measures**

Band-power ratios describe the relative contribution of two frequency
bands. They can help identify changes in the spectral balance of EEG
activity.

**Caveats**

- Ratios can become very large when the denominator is small.
- They are sensitive to noise and changes in the underlying band powers.
- A ratio alone does not establish a clinical interpretation.

**Number of features:** 4 channels × 3 ratios = 12.

---

## 4. Spectral entropy (`entropy`)

**Formula**

First, normalize the PSD values within 1–45 Hz:

`p_k = Pxx(k) / sum(Pxx)`

Then calculate normalized Shannon entropy:

`H = -sum(p_k * log2(p_k)) / log2(N)`

where N is the number of frequency bins included in the calculation.

**Parameters**

- PSD estimation: Welch's method.
- Frequency range: 1–45 Hz.
- Logarithm base: 2.
- Entropy is normalized to the range 0–1.

**Column names**

`entropy__{channel}__spectral`

Examples:
- `entropy__T7__spectral`
- `entropy__F8__spectral`

**What it measures**

Spectral entropy measures how evenly EEG power is distributed
across frequency bins.

- Low entropy: power is concentrated in a small number of frequencies.
- High entropy: power is distributed more uniformly.

**Caveats**

- Entropy depends on the selected frequency range and frequency
  resolution.
- Frequency bins with zero probability contribute zero to entropy.
- The number of bins used for normalization must be consistent.

**Expected sanity checks**

- A clean 10 Hz sine wave should have relatively low entropy.
- White noise should have relatively high entropy.

**Number of features:** 4 channels × 1 = 4.

---

## 5. Hjorth parameters (`hjorth`)

Hjorth parameters describe the time-domain characteristics of an EEG
signal using the signal and its discrete first difference.

Let x be the signal and dx its first difference.

### 5.1 Activity

**Formula**

`Activity = variance(x)`

**What it measures**

Activity represents the variance of the signal and describes its
overall amplitude or power.

### 5.2 Mobility

**Formula**

`Mobility = sqrt(variance(dx) / variance(x))`

**What it measures**

Mobility estimates the mean frequency-related content of the signal.
It describes how rapidly the signal changes over time.

### 5.3 Complexity

**Formula**

`Complexity = Mobility(dx) / Mobility(x)`

**What it measures**

Complexity describes how the frequency characteristics of the signal
change compared with those of its first derivative.

**Parameters**

- Calculated separately for each channel.
- First difference is calculated from consecutive samples.
- Sampling frequency: 200 Hz.

**Column names**

`hjorth__{channel}__{parameter}`

where parameter is:
- `activity`
- `mobility`
- `complexity`

Examples:
- `hjorth__T7__activity`
- `hjorth__F8__mobility`
- `hjorth__Cz__complexity`

**Caveats**

- Mobility and complexity are sensitive to noise.
- Variance close to zero requires numerical safeguarding.
- The definition of the discrete derivative must be consistent.

**Expected sanity checks**

For a clean sine wave of frequency f:

`Mobility ≈ 2 * sin(pi * f / fs)`

where fs is the sampling frequency.

Complexity should be close to 1 for a clean sine wave.

**Number of features:** 4 channels × 3 parameters = 12.

---

## 6. Statistical features (`stats`)

These features describe the statistical distribution of the signal
within each EEG window.

### 6.1 Standard deviation (`std`)

**Formula**

`std = sqrt(mean((x - mean(x))^2))`

Population standard deviation is used (`ddof = 0`).

**What it measures**

Describes the spread of signal amplitudes around the mean.

### 6.2 Skewness (`skew`)

**Formula**

`skew = mean((x - mean(x))^3) / std(x)^3`

**What it measures**

Describes the asymmetry of the signal amplitude distribution.

- Positive skew: a longer right tail.
- Negative skew: a longer left tail.
- Approximately zero: a symmetric distribution.

### 6.3 Kurtosis (`kurtosis`)

**Formula**

`kurtosis = mean((x - mean(x))^4) / std(x)^4 - 3`

This is excess kurtosis (Fisher definition).

**What it measures**

Describes the tail heaviness of the signal amplitude distribution
relative to a Gaussian distribution.

- Approximately zero: Gaussian-like excess kurtosis.
- Positive: heavier tails.
- Negative: lighter tails.

**Parameters**

- Calculated separately for each channel and window.
- Population standard deviation (`ddof = 0`).
- Excess kurtosis, not Pearson kurtosis.

**Column names**

`stats__{channel}__{statistic}`

Examples:
- `stats__T7__std`
- `stats__F8__skew`
- `stats__Cz__kurtosis`

**Caveats**

- Skewness and kurtosis can be strongly affected by artifacts.
- Constant or nearly constant signals require numerical safeguarding.
- The kurtosis convention must remain excess kurtosis.

**Expected sanity checks**

For Gaussian noise:
- Skewness should be approximately 0.
- Excess kurtosis should be approximately 0.

**Number of features:** 4 channels × 3 statistics = 12.

---

## 7. Connectivity features

Connectivity features describe statistical relationships between
pairs of EEG channels. They do not establish causality.

The six channel pairs are:

1. T7-F8
2. T7-Cz
3. T7-P4
4. F8-Cz
5. F8-P4
6. Cz-P4

All connectivity features are calculated separately for the five
frequency bands.

### 7.1 Magnitude-squared coherence (`coh`)

**Formula**

`Cxy(f) = |Pxy(f)|^2 / (Pxx(f) * Pyy(f))`

where:
- Pxx and Pyy are the PSD estimates of the two signals.
- Pxy is their cross-spectral density.

The feature is the average coherence across frequency bins
belonging to the selected band.

**Parameters**

- Method: `scipy.signal.coherence`.
- Frequency bands: delta, theta, alpha, beta, gamma.
- Calculated for all six channel pairs.

**Column names**

`coh__{pair}__{band}`

Examples:
- `coh__T7-F8__delta`
- `coh__T7-Cz__alpha`
- `coh__Cz-P4__gamma`

**What it measures**

Coherence measures the frequency-specific linear relationship
between two EEG signals.

**Caveats**

- Values range from 0 to 1.
- Coherence can be affected by common sources, volume conduction
  and reference choice.
- High coherence does not prove direct communication between
  brain regions.

**Number of features:** 6 pairs × 5 bands = 30.

### 7.2 Phase-locking value (`plv`)

**Formula**

First, bandpass-filter both signals and calculate their
instantaneous phases using the Hilbert transform.

Then calculate:

`PLV = abs(mean(exp(1j * (phase_x - phase_y))))`

**Parameters**

- Bandpass filtering is performed separately for each frequency band.
- Instantaneous phase is extracted using the Hilbert transform.
- Calculated for all six channel pairs and five bands.

**Column names**

`plv__{pair}__{band}`

Examples:
- `plv__T7-F8__theta`
- `plv__F8-Cz__beta`
- `plv__Cz-P4__gamma`

**What it measures**

PLV measures the consistency of the phase difference between
two signals over time.

**Caveats**

- Values range from 0 to 1.
- PLV measures phase synchronization, not signal amplitude.
- Filtering choices and short windows can affect the estimate.
- Common sources and volume conduction may influence phase
  relationships.

**Number of features:** 6 pairs × 5 bands = 30.

### 7.3 Weighted phase-lag index (`wpli`)

**Formula**

Using the imaginary part of the cross-spectrum:

`wPLI = abs(mean(Im(Sxy))) / mean(abs(Im(Sxy)))`

where Sxy is the cross-spectrum of the two signals.

The calculation is performed over the spectral estimates
belonging to the selected frequency band.

**Parameters**

- Cross-spectral estimates are calculated for each channel pair.
- The imaginary component of the cross-spectrum is used.
- Calculated for all six channel pairs and five bands.

**Column names**

`wpli__{pair}__{band}`

Examples:
- `wpli__T7-F8__delta`
- `wpli__T7-P4__alpha`
- `wpli__F8-P4__gamma`

**What it measures**

wPLI measures phase synchronization while reducing the influence
of instantaneous, zero-phase relationships between signals.

**Caveats**

- Values range from 0 to 1.
- A zero denominator requires numerical safeguarding.
- Estimates can be unstable with short recordings or few
  independent spectral observations.
- wPLI reduces, but does not eliminate, volume-conduction effects.

**Number of features:** 6 pairs × 5 bands = 30.

---

## 8. Feature count summary

| Feature family | Calculation | Number |
|---|---|---:|
| `abspower` | 4 channels × 5 bands | 20 |
| `relpower` | 4 channels × 5 bands | 20 |
| `ratio` | 4 channels × 3 ratios | 12 |
| `entropy` | 4 channels × 1 measure | 4 |
| `hjorth` | 4 channels × 3 parameters | 12 |
| `stats` | 4 channels × 3 statistics | 12 |
| `coh` | 6 pairs × 5 bands | 30 |
| `plv` | 6 pairs × 5 bands | 30 |
| `wpli` | 6 pairs × 5 bands | 30 |
| **Total** | | **170** |

### Feature sets

- `bandpower`: `abspower` + `relpower` = 40 features.
- `all`: all nine feature families = 170 features.

---

## 9. General implementation notes

1. All features are calculated independently for each EEG window.
2. Channel and pair ordering must follow `INTERFACES.md`.
3. Feature names must follow `family__location__detail`.
4. The feature table must contain the five identifier columns
   followed by the selected feature columns.
5. The final feature table must not contain NaN or infinite values.
6. Numerical safeguards must be applied consistently to divisions,
   logarithms and calculations involving zero variance.
7. PSD estimation, filtering, frequency-bin selection and numerical
   conventions must be consistent across all subjects and windows.
8. The implementation should be validated using synthetic signals
   before being used for real EEG recordings.

---

## 10. Implementation conventions requiring team confirmation

The interface document defines the feature families, column names,
frequency bands and feature counts. It does not specify every
mathematical implementation detail.

The following conventions are documented as proposed choices and
must be checked against the actual implementation and agreed by BME:

| Feature | Proposed convention to confirm |
|---|---|
| Absolute power | Welch PSD followed by numerical integration and log10 |
| Relative power | Band power divided by total power over 1–45 Hz |
| Ratios | Linear band-power ratios, before logarithmic transformation |
| Spectral entropy | Normalized Shannon entropy using base-2 logarithms |
| Hjorth | Variance and consecutive-sample first differences |
| Standard deviation | Population standard deviation (`ddof=0`) |
| Kurtosis | Fisher excess kurtosis (Gaussian reference = 0) |
| Coherence | Magnitude-squared coherence, averaged within each band |
| PLV | Hilbert-transform phase difference after bandpass filtering |
| wPLI | Absolute mean imaginary cross-spectrum divided by mean absolute imaginary cross-spectrum |

The implementation must also document and use consistent values for:

- Welch segment length, overlap and window function.
- Frequency-bin selection at band boundaries.
- Bandpass filter type, order and phase behaviour for PLV.
- The frequency-bin and segment averaging procedure for wPLI.
- Numerical safeguards for zero denominators and zero variance.

These choices must be reviewed with the team before implementation
is considered final. The feature names and counts above remain fixed
by the B3 interface contract.

---

## 11. F1 feature-family dictionary

This table is the master reference for the features, their formulas, parameters,
column naming conventions, interpretation and limitations.

### Shared parameters

- Sampling frequency: 200 Hz.
- Window length: 4 seconds (800 samples).
- Window overlap: 50%.
- Spectral analysis range: 1–45 Hz.
- Channels: T7, F8, Cz, P4.
- Channel pairs: T7-F8, T7-Cz, T7-P4, F8-Cz, F8-P4, Cz-P4.
- Bands: delta [1,4], theta [4,8], alpha [8,13], beta [13,30],
  gamma [30,45] Hz, integrated over their exact frequency limits.
- PSD values at band edges are obtained by linear interpolation.
- Band power is calculated using trapezoidal integration.
- Adjacent bands share only their common endpoint; their integration
  intervals do not overlap.
- Spectral band powers are calculated from the power spectral density (PSD).
- Welch segment length, segment overlap and window type must be specified
  by the F2 implementation and kept consistent across all spectral features.

| Family | Formula | Parameters | Column names | What it measures | Caveats |
|---|---|---|---|---|---|
| `abspower` | `log10(∫ PSD(f) df)` within each band | Welch PSD; 5 bands; 4 channels | `abspower__{channel}__{band}` (20) | Absolute signal power in each frequency band | Logarithm requires positive power; define a numerical safeguard for zero or near-zero power. |
| `relpower` | `band_power / total_power_1_45Hz` | Same PSD and bands; total range 1–45 Hz | `relpower__{channel}__{band}` (20) | Proportion of total spectral power in each band | Undefined when total power is zero; values depend on the selected frequency range. |
| `ratio` | `theta/beta`, `theta/alpha`, `alpha/beta` using linear band powers | 3 ratios per channel | `ratio__{channel}__{theta_beta\|theta_alpha\|alpha_beta}` (12) | Relative balance between selected frequency bands | Denominators can be zero or very small; calculate ratios before logarithmic conversion. |
| `entropy` | `-Σ pᵢ log2(pᵢ) / log2(N)`, where `pᵢ` is normalized PSD | PSD bins in 1–45 Hz; 4 channels | `entropy__{channel}__spectral` (4) | Normalized spectral entropy; higher values indicate a more dispersed spectrum | Requires a non-zero PSD sum; the result depends on frequency resolution and the number of bins. |
| `hjorth` | Activity = `var(x)`; Mobility = `sqrt(var(dx)/var(x))`; Complexity = `Mobility(dx)/Mobility(x)` | Time-domain signal and first difference; 3 measures per channel | `hjorth__{channel}__{activity\|mobility\|complexity}` (12) | Signal power, relative rate of change and change in signal mobility | Zero variance or zero derivative variance can make ratios undefined; units differ between measures. |
| `stats` | Population standard deviation, skewness and Fisher excess kurtosis | Time-domain samples; 3 measures per channel | `stats__{channel}__{std\|skew\|kurtosis}` (12) | Signal dispersion, asymmetry and tail/heaviness characteristics | Skewness and kurtosis are unreliable or undefined for constant or very short signals. |
| `coh` | Mean magnitude-squared coherence, `|Sxy(f)|² / (Sxx(f) Syy(f))`, within each band | Welch cross-spectral estimates; 6 pairs; 5 bands | `coh__{pair}__{band}` (30) | Linear frequency-domain coupling between two channels | Estimates depend on segment length and averaging; coherence does not establish causality. |
| `plv` | `|mean(exp(j(φx(t)-φy(t))))|` within each band | Band-pass filtering, Hilbert phase and 6 pairs × 5 bands | `plv__{pair}__{band}` (30) | Consistency of phase difference between two channels | Sensitive to filtering choices and phase estimation quality; does not measure coupling strength. |
| `wpli` | `|mean(Im(Sxy))| / mean(|Im(Sxy)|)` within each band | Imaginary cross-spectrum; 6 pairs × 5 bands | `wpli__{pair}__{band}` (30) | Consistency of the lagged, non-zero imaginary component of coupling | Undefined when the denominator is zero; depends on spectral estimation and averaging. |

### Feature-count check

- Channel families: `abspower` (20), `relpower` (20), `ratio` (12),
  `entropy` (4), `hjorth` (12), `stats` (12).
- Pair families: `coh` (30), `plv` (30), `wpli` (30).
- Total: 170 feature columns.
- `bandpower` feature set: `abspower` + `relpower` = 40 columns.
- `all` feature set: all nine families = 170 columns.

