
# Brain activity under auditory stimulation

NTUA MasterTEAM, "Biosignal Acquisition and Processing", Assignment #4.

Project skeleton: each member implements their own module. Read `CLAUDE.md` first (task, methodology,
dataset pitfalls, interfaces between modules).



## Check the Python version

```bash
python3 --version
```

## Setup

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Data: [PhysioNet auditory-eeg 1.0.0](https://physionet.org/content/auditory-eeg/1.0.0/).

The original and converted datasets are stored in `data/`,
which is excluded from Git.



## Layout

| Path | Content | Owner |
|---|---|---|
| `src/data/` | Dataset download, verification and loading | Giannis (CS-1) |
| `src/preprocess/` | Filtering, resampling, EMD and windowing | Giannis (CS-1) |
| `src/features/` | Spectral, statistical and connectivity features | Mitsos (BME) |
| `src/models/` | Classification pipelines and parameter grids | Manos (CS-2) |
| `src/evaluate/` | Subject-wise CV, metrics and statistical analysis | CS-2 / MAT |
| `scripts/` | Synthetic data, diagnostics and visualization | CS-1 |
| `configs/` | Experiment and preprocessing settings | Shared |
| `notebooks/` | Reproducible project demonstrations | Shared |
| `results/` | Generated experimental outputs | Shared |
| `tests/` | Automated software tests | Shared |
| `docs/` | Project interfaces and documentation | Shared |





## Synthetic development data (D1)

Synthetic fixtures allow team members to develop their
modules independently of the real EEG preprocessing pipeline.

### Installation

```bash
python -m pip install -r requirements.txt
```

### Generate synthetic data

```bash
python scripts/generate_stubs.py
```

### Generated outputs

All synthetic files are stored in data/stub/.

- Synthetic EEG signal: (4, 24000)
- Windowed EEG signal: (59, 4, 800)
- Feature table: (1200, 175)
- Random predictions for problems A, B and C
- Random per-subject evaluation metrics

The generator uses a fixed random seed of 42.

All generated values are artificial. Metrics are not
calculated from the predictions. These files are intended
only for software development and testing.



## Dataset preparation (D2)

### Dataset source

Auditory evoked potential EEG-Biometric dataset, version 1.0.0.

https://physionet.org/content/auditory-eeg/1.0.0/

### Download, verify and convert

From the project root, execute:

```bash
python -m src.data.download
```

The downloader verifies the original CSV files using the
official SHA-256 checksum manifest, downloads missing files
and converts the 240 segmented EEG recordings to Parquet
using Snappy compression.

### Data directories

- data/raw/: Original PhysioNet files
- data/parquet/: Converted EEG recordings
- data/stub/: Synthetic development data from D1

### Load a recording

```python
from src.data.loader import load_signal

signal = load_signal(
    "data/parquet/Segmented_Data/s01_ex05.parquet"
)

print(signal.shape)
```

The loader returns a NumPy array with shape (4, n_samples).

Channel order: T7, F8, Cz, P4.
Sampling frequency: 200 Hz.

### Automated validation

```bash
python -m pytest tests/test_loader.py -v
```

Validation results:

- 240 EEG recordings
- 20 participants
- 12 recordings per participant
- 241 original CSV files verified
- 240 Parquet recordings generated
- All 9 automated tests passed


### Storage efficiency

Measured total file sizes:

| Format | Size |
|---|---:|
| Original CSV | 448.67 MiB |
| Parquet | 157.96 MiB |
| Storage saved | 290.71 MiB |

- Storage reduction: 64.79%
- Compression ratio: 2.84x

Automated tests confirmed numerical equivalence between
the original CSV and converted Parquet recordings.

### Dataset inspection

Inspect the complete dataset:

```bash
python -m scripts.inspect_dataset
```

Inspect a specific recording:

```bash
python -m scripts.inspect_dataset --recording s10_ex08
```

Dataset inspection results:

- 240 EEG recordings
- 20 participants
- 12 recordings per participant
- 120 resting-state recordings
- 120 auditory stimulation recordings
- 5,790,599 time samples
- 23,162,396 individual EEG measurements
- 8.0425 hours of recordings
- Zero NaN values
- Zero infinite values
- 234 recordings with a duration of exactly 120 seconds
- Three recordings shorter than 120 seconds
- Three recordings longer than 120 seconds

Diagnostic CSV files are automatically generated in
`results/diagnostics/`.

No signal preprocessing is applied during D2.



## EEG preprocessing (D3)

### Objective

Transform the original segmented EEG recordings into
preprocessed signals suitable for subsequent windowing,
feature extraction and classification.

The implementation preserves the four-channel structure
and uses the settings defined in `configs/default.yaml`.

### Preprocessing methodology

The preprocessing pipeline applies the following operations
in sequence:

1. Input signal validation
2. Conditional resampling
3. Linear detrending
4. 50 Hz notch filtering
5. 1–45 Hz Butterworth bandpass filtering
6. Output signal validation

All filtering operations are applied independently to
each EEG channel along the time axis.

Digital filtering uses second-order sections (SOS) and
forward-backward filtering to avoid phase distortion.

### Preprocessing parameters

| Parameter | Value |
|---|---|
| Original sampling frequency | 200 Hz |
| Target sampling frequency | 200 Hz |
| Channel order | T7, F8, Cz, P4 |
| Detrending | Linear |
| Notch frequency | 50 Hz |
| Notch quality factor | 30 |
| Bandpass range | 1–45 Hz |
| Butterworth prototype order | 4 |
| Filtering method | Zero-phase forward-backward SOS |
| Amplitude normalization | Not applied |
| Recording truncation | Applied separately in D4 |
| EMD | Disabled by default |

The Butterworth bandpass has an eighth-order single-pass
realization. Forward-backward filtering squares its
magnitude response and cancels phase distortion.

The notch quality factor and Butterworth prototype order
are engineering choices documented in the configuration.

### Implementation

The preprocessing pipeline is implemented in:

`src/preprocess/pipeline.py`

Available functions:

- `validate_signal()`
- `resample_signal()`
- `detrend_signal()`
- `notch_filter()`
- `bandpass_filter()`
- `preprocess()`

### Usage example

```python
import yaml

from src.data.loader import load_signal
from src.preprocess.pipeline import preprocess

with open("configs/default.yaml") as file:
    config = yaml.safe_load(file)

raw = load_signal(
    "data/parquet/Segmented_Data/s01_ex05.parquet"
)

cleaned, fs = preprocess(raw, 200, config)

print(cleaned.shape)
print(fs)
```

Expected output for this recording:

```text
(4, 24000)
200
```

### Automated testing

Run the preprocessing unit tests:

```bash
python -m pytest tests/test_preprocess.py -v
```

Run the combined D2 and D3 tests:

```bash
python -m pytest tests/test_loader.py tests/test_preprocess.py -v
```

Verified results:

| Test suite | Passed | Execution time |
|---|---:|---:|
| D3 preprocessing tests | 15/15 | 0.38 s |
| Combined D2 and D3 tests | 24/24 | 2.86 s |

Execution times were measured on the development machine
and may vary across environments.

The tests verify input validation, resampling, detrending,
frequency attenuation, signal dimensions, channel order
and preservation of the original input array.

### Real EEG validation

Validate the default recording:

```bash
python -m scripts.validate_preprocessing
```

Validate a different recording:

```bash
python -m scripts.validate_preprocessing --recording s10_ex08
```

Validate the entire dataset:

```bash
python -m scripts.validate_preprocessing --all
```

Full dataset validation results:

| Metric | Result |
|---|---:|
| Total recordings | 240 |
| Successfully preprocessed | 240 |
| Failed recordings | 0 |
| Time samples preserved | 5,790,599 |
| EEG measurements processed | 23,162,396 |
| Recording duration | 8.0425 hours |
| Sampling frequency | 200 Hz |
| Non-finite output values | 0 |

All recordings retained their original number of channels
and time samples.

### Before-and-after numerical analysis

Two illustrative recordings were inspected:

- S01 EX05: Native-language music, in-ear stimulation
- S10 EX08: Native-language music, bone conduction

Standard deviation reduction after preprocessing:

| Channel | S01 EX05 | S10 EX08 |
|---|---:|---:|
| T7 | 56.59% | 34.40% |
| F8 | 43.44% | 49.43% |
| Cz | 50.35% | 30.47% |
| P4 | 68.85% | 24.94% |
| Mean reduction | 54.81% | 34.81% |

Substantial baseline offsets were suppressed, resulting
in mean signal amplitudes close to zero.

Standard deviation reductions describe changes in signal
variability and do not directly quantify noise removal.


### Scientific visualizations

Generate, save and display EEG figures:

```bash
python -m scripts.visualize_preprocessing
```

Select another recording:

```bash
python -m scripts.visualize_preprocessing --recording s10_ex08
```

Generate figures without opening interactive windows:

```bash
python -m scripts.visualize_preprocessing --no-show
```

Each execution generates four figures:

- Original EEG waveforms
- Preprocessed EEG waveforms
- Before-and-after time-domain comparison
- Before-and-after power spectral density comparison

Figures are saved as PNG files at 300 DPI in:

`results/figures/preprocessing/`

### Power spectral density

Power spectral density is estimated using Welch's method.

| Parameter | Value |
|---|---|
| Window function | Hann |
| Segment duration | 4 seconds |
| Segment length | 800 samples |
| Segment overlap | 50% |
| Frequency bin spacing | 0.25 Hz |
| Nyquist frequency | 100 Hz |

The PSD comparisons for S01 EX05 and S10 EX08 demonstrate:

- Attenuation of low-frequency components
- Suppression of prominent 50 Hz spectral peaks
- Strong attenuation of frequencies above 45 Hz
- Preservation of spectral information well inside the passband
- Preservation of visible alpha-band spectral peaks

These observations are qualitative and based on the
two inspected recordings.

### Reusable diagnostic scripts


| Script | Purpose |
|---|---|
| `scripts/inspect_dataset.py` | Dataset inventory and raw signal statistics |
| `scripts/validate_preprocessing.py` | Numerical and full dataset validation |
| `scripts/visualize_preprocessing.py` | Time-domain and frequency-domain figures |
| `scripts/validate_windowing.py` | Duration truncation and windowing validation |
| `scripts/visualize_windowing.py` | Windowing methodology and dataset distribution figures |

All scripts reuse the existing data loader and
preprocessing implementation without duplicating
production functionality.

### Generated outputs

Diagnostic CSV files are stored in:

`results/diagnostics/`

Scientific figures are stored in:

`results/figures/preprocessing/`

Generated diagnostics include:

- Recording inventory
- Raw channel statistics
- Before-and-after preprocessing statistics
- Full dataset validation results

Generated diagnostics and individual-recording figures
are kept locally and can be reproduced using the
provided scripts.

The original EEG recordings are never overwritten.

### Limitations

Successful preprocessing does not guarantee artifact-free EEG.

Transient artifacts may remain when their frequency
components overlap with the selected EEG passband.

For example, the F8 channel of S01 EX05 retains substantial
transient amplitude excursions after filtering.

Reductions in standard deviation describe reductions in
signal variability and must not be interpreted directly
as measurements of noise removal.

The inspected PSD figures demonstrate qualitative spectral
attenuation. Exact attenuation in decibels has not been
quantified in this task.

The two selected recordings are illustrative examples
and do not establish differences between auditory
stimulation methods.

Recording truncation and windowing are implemented separately
in D4, after the preprocessing stage.
Systematic signal quality assessment is deferred to D5.
Resting-state feature normalization is deferred to D6.
Optional EMD preprocessing is deferred to D7.


## EEG windowing and duration cap (D4)

### Objective

Transform continuous preprocessed EEG recordings into
fixed-length overlapping windows suitable for subsequent
feature extraction and machine-learning classification.

Recording duration is standardized using a configurable
maximum duration, while shorter recordings are preserved.

### Implementation

The windowing implementation is located in:

`src/preprocess/windowing.py`

Available functions:

| Function | Responsibility |
|---|---|
| `truncate_signal()` | Limit the recording to a configured maximum duration |
| `sliding_windows()` | Generate complete overlapping EEG windows |
| `window_recording()` | Apply the duration cap and windowing configuration |

The implementation preserves the original channel order:

T7, F8, Cz, P4.

Windowing does not apply additional filtering,
normalization or amplitude transformations.

### Windowing parameters

All settings are defined in `configs/default.yaml`.

| Parameter | Default value |
|---|---|
| Sampling frequency | 200 Hz |
| Maximum recording duration | 120 seconds |
| Maximum retained samples per channel | 24,000 |
| Window duration | 4 seconds |
| Window overlap | 50% |
| Window stride | 2 seconds |
| Samples per window per channel | 800 |
| Shared samples between adjacent windows | 400 |
| Complete windows per 120-second recording | 59 |

Relevant configuration:

```yaml
preprocess:
  max_duration_s: 120

window:
  length_s: 4.0
  overlap: 0.5
```

These are existing configuration parameters.
No changes to the configuration schema are required.

### Processing methodology

The signal preparation sequence is:

1. Load the original EEG recording.
2. Apply D3 preprocessing.
3. Apply the configured maximum duration.
4. Generate complete overlapping windows.
5. Pass each window to the feature extraction stage.

The duration cap retains the beginning of each recording.

Recordings shorter than the maximum duration are preserved.

Incomplete final windows are discarded without zero-padding.

When the retained signal passes input validation but contains
fewer samples than one complete window, sliding_windows()
returns an empty array with shape:

`(0, 4, samples_per_window)`

Invalid signals or settings raise a ValueError.

The input signal is not modified.

### Mathematical formulation

Let:

- fs: sampling frequency in Hz.
- N: number of retained time samples.
- L: window length in samples.
- O: fractional overlap.
- H: window stride in samples.
- W: number of complete windows.

The window length is calculated as:

```text
L = round(length_s × fs)
```

The window stride is calculated as:

```text
H = round(L × (1 - O))
```

The number of complete windows is:

```text
W = max(0, floor((N - L) / H) + 1)
```

For the default configuration:

```text
N = 120 × 200 = 24000
L = 4 × 200 = 800
H = 800 × (1 - 0.5) = 400

W = floor((24000 - 800) / 400) + 1
  = 59
```

The resulting NumPy array has shape:

```text
(59, 4, 800)
```

The dimensions represent:

```text
(number_of_windows, number_of_channels, samples_per_window)
```

### Usage example

```python
import yaml

from src.data.loader import load_signal
from src.preprocess.pipeline import preprocess
from src.preprocess.windowing import window_recording

with open("configs/default.yaml") as file:
    config = yaml.safe_load(file)

raw = load_signal(
    "data/parquet/Segmented_Data/s01_ex05.parquet"
)

cleaned, fs = preprocess(raw, 200, config)

windows = window_recording(cleaned, fs, config)

print(windows.shape)
```

Expected output:

```text
(59, 4, 800)
```

### Alternative experimental configurations

Window duration and overlap can be modified through the
configuration without changing the source code.

| Window duration | Overlap | Windows per 120 s | Samples per window |
|---:|---:|---:|---:|
| 2 s | 0% | 60 | 400 |
| 2 s | 50% | 119 | 400 |
| 4 s | 0% | 30 | 800 |
| 4 s | 50% | 59 | 800 |
| 8 s | 0% | 15 | 1,600 |
| 8 s | 50% | 29 | 1,600 |

All six configurations have been verified through
automated unit tests.

These settings support the subsequent window-length
and overlap ablation experiments.

### Automated testing

Run the D4 unit tests:

```bash
python -m pytest tests/test_windowing.py -v
```

Run the complete project regression suite:

```bash
python -m pytest -v
```

Verified results:

| Test component | Passed |
|---|---:|
| D2 dataset loader | 9/9 |
| D3 preprocessing | 15/15 |
| D4 windowing | 39/39 |
| E1 nested cross-validation | 11/11 |
| Total | 74/74 |

The 39 D4 tests verify duration truncation, window
dimensions, sample-level overlap, channel preservation,
boundary conditions, invalid settings, input preservation
and configuration integration.

The D4 tests do not require the downloaded EEG dataset
and can be executed automatically through GitHub Actions.

The complete local regression suite produced two expected
warnings from intentionally invalid KFold splitting
strategies used in the E1 leakage detection tests.

### Full dataset validation

Validate the complete D2–D4 processing sequence:

```bash
python -m scripts.validate_windowing
```

The script processes all 240 real EEG recordings
individually and verifies:

- Correct duration truncation.
- Expected window dimensions.
- Expected number of complete windows.
- Exact sample-level window contents.
- Preservation of channel order.
- Absence of NaN and infinite values.

Validation results are saved locally to:

`results/diagnostics/windowing_validation.csv`

### Real EEG validation results

| Metric | Result |
|---|---:|
| Participants | 20 |
| Total recordings | 240 |
| Successfully validated recordings | 240 |
| Failed recordings | 0 |
| Complete EEG windows | 14,134 |
| Duration-capped recordings | 3 |
| Discarded time samples due to cap | 40,368 |
| Unused tail samples | 631 |
| Recordings without complete windows | 0 |
| NaN values | 0 |
| Infinite values | 0 |

All observed window counts matched the mathematical
predictions.

The resulting windows contain 45,228,800 EEG values,
including repeated samples due to window overlap.

### Non-standard recording durations

Six recordings differ from the standard duration
of 120 seconds.

| Recording | Original duration (s) | Retained duration (s) | Complete windows |
|---|---:|---:|---:|
| s03_ex06 | 119.520 | 119.520 | 58 |
| s03_ex07 | 220.820 | 120.000 | 59 |
| s05_ex05 | 200.570 | 120.000 | 59 |
| s17_ex10 | 140.450 | 120.000 | 59 |
| s19_ex01_s03 | 116.780 | 116.780 | 57 |
| s20_ex01_s03 | 74.855 | 74.855 | 36 |

The duration cap removes 40,368 time samples per channel,
equivalent to 201.840 seconds of recording time.

Incomplete final windows leave 631 unused time samples
per channel, equivalent to 3.155 seconds.

No complete recordings are excluded during D4.

### Window-count distribution

| Complete windows per recording | Number of recordings |
|---:|---:|
| 36 | 1 |
| 57 | 1 |
| 58 | 1 |
| 59 | 237 |
| Total | 240 |

A total of 98.75% of recordings produce exactly 59 windows.

The theoretical maximum is 14,160 windows if all 240
recordings have a duration of at least 120 seconds.

The observed total of 14,134 windows corresponds to
99.82% of that theoretical maximum.

### Windows by experiment

| Experiment | Condition | Complete windows |
|---|---|---:|
| EX01 | Rest, eyes open | 3,515 |
| EX02 | Rest, eyes closed | 3,540 |
| EX05 | Native, in-ear | 1,180 |
| EX06 | Non-native, in-ear | 1,179 |
| EX07 | Neutral, in-ear | 1,180 |
| EX08 | Native, bone conduction | 1,180 |
| EX09 | Non-native, bone conduction | 1,180 |
| EX10 | Neutral, bone conduction | 1,180 |
| Total | | 14,134 |

The dataset contains:

- 7,055 resting-state windows.
- 7,079 auditory stimulation windows.

The resting-state windows are relevant to the subsequent
resting-state normalization stage.

### Initial classification class distributions

Problem A: In-ear versus bone conduction.

| Class | Windows |
|---|---:|
| In-ear | 3,539 |
| Bone conduction | 3,540 |
| Total | 7,079 |

Problem B: In-ear music classification.

| Class | Windows |
|---|---:|
| Native | 1,180 |
| Non-native | 1,179 |
| Neutral | 1,180 |
| Total | 3,539 |

Problem C: Bone-conduction music classification.

| Class | Windows |
|---|---:|
| Native | 1,180 |
| Non-native | 1,180 |
| Neutral | 1,180 |
| Total | 3,540 |

The initial auditory window distributions are almost
perfectly balanced across classification classes.

Class distributions must be reassessed if subsequent
processing introduces recording or window exclusions.

### Scientific visualizations

Generate, save and display D4 figures:

```bash
python -m scripts.visualize_windowing
```

Generate figures without opening interactive windows:

```bash
python -m scripts.visualize_windowing --no-show
```

Select a different recording and window:

```bash
python -m scripts.visualize_windowing --recording s10_ex08 --window-index 10
```

The default execution generates five figures:

| Figure | Purpose |
|---|---|
| `s03_ex07_duration_cap.png` | Duration truncation across four EEG channels |
| `s01_ex05_sliding_windows.png` | Illustration of overlapping EEG windows |
| `s01_ex05_window_00.png` | Individual four-channel EEG window |
| `window_count_distribution.png` | Distribution of windows per recording |
| `windows_by_experiment.png` | Window counts per experimental condition |

Figures are saved as PNG files at 300 DPI in:

`results/figures/windowing/`

The first three figures use actual preprocessed EEG
recordings. The remaining two summarize the full dataset.

Dataset-level figures require the generated validation CSV.

Rerun the validation script whenever the windowing
configuration changes.

### Generated outputs

Diagnostic statistics are stored in:

`results/diagnostics/windowing_validation.csv`

Scientific figures are stored in:

`results/figures/windowing/`

Generated CSV files and figures are excluded from Git
and can be reproduced using the provided scripts.

The original EEG recordings are never overwritten.

### Limitations

Windowing is performed after D3 preprocessing.

Because forward-backward filtering is applied to the
complete recording before duration truncation, samples
beyond the duration cap can influence retained filtered
samples.

Incomplete final windows are discarded rather than padded.

Overlapping windows share EEG samples and are therefore
statistically dependent.

The 14,134 windows originate from 20 participants and
240 recordings. They must not be interpreted as
14,134 independent observations.

Subject-wise cross-validation is necessary to prevent
windows belonging to the same participant from appearing
in both training and testing sets.

Successful numerical validation does not establish
that every EEG window is artifact-free.

The subsequent D5 stage investigates signal quality.

The selected visualization recordings are illustrative
examples and do not establish dataset-wide physiological
conclusions.

---

## EEG signal quality and Filtered_Data sanity check (D5)

### Objective

D5 evaluates the quality and amplitude variability of the EEG dataset
and compares the project's preprocessing pipeline against the filtered
recordings provided by the original dataset authors.

The main objectives are to:

- Verify recording lengths across the complete dataset.
- Calculate per-channel standard deviation before and after preprocessing.
- Identify unusually high or low amplitude variability.
- Investigate representative unusual recordings.
- Compare spectral characteristics against the authors' Filtered_Data.
- Document signal-quality limitations relevant to feature extraction
  and classification.

D5 is an independent diagnostic stage. It does not modify the production
preprocessing pipeline or automatically exclude recordings, channels,
or windows.

### Implementation

The D5 implementation consists of four Python files.

| File | Responsibility |
|---|---|
| `scripts/assess_signal_quality.py` | Dataset-wide descriptive statistics and exploratory SD outlier detection |
| `scripts/compare_filtered_data.py` | Matched spectral comparison against the authors' filtered recordings |
| `scripts/visualize_signal_quality.py` | Dataset-wide scientific visualizations |
| `tests/test_signal_quality.py` | Automated mathematical and input-validation tests |

The implementation reuses the existing D2 data loader and D3
preprocessing pipeline.

No additional Python dependencies are required.

### Processing workflow

```text
Segmented_Data
       |
       v
D2 EEG loader
       |
       +-------------------------------+
       |                               |
       v                               v
Original signal                  D3 preprocessing
       |                               |
       v                               v
Raw channel statistics          Cleaned channel statistics
       |                               |
       +---------------+---------------+
                       |
                       v
             Signal quality assessment
                       |
                       v
             Exploratory IQR flags
                       |
                       v
            Diagnostic CSV tables
```

The reference spectral comparison follows a separate workflow.

```text
Segmented_Data                 Filtered_Data
       |                             |
       v                             |
D3 preprocessing                     |
       |                             |
       v                             v
Our cleaned EEG              Authors' filtered EEG
       |                             |
       +-------------+---------------+
                     |
                     v
            Matched Welch PSD
                     |
                     v
           Spectral band powers
                     |
                     v
          Relative power in dB
```

The original segmented EEG spectrum is also included in every spectral
comparison figure.

### Dataset coverage

The complete segmented EEG dataset was assessed.

| Property | Value |
|---|---:|
| Participants | 20 |
| Recordings | 240 |
| EEG channels | 4 |
| Recording-channel combinations | 960 |
| Original sampling frequency | 200 Hz |
| Nominal recording duration | 120 seconds |

The standardized channel order is:

```python
CHANNELS = ["T7", "F8", "Cz", "P4"]
```

The quality assessment uses the full recording duration before and
after D3 preprocessing.

The D4 duration cap is deliberately not applied during this diagnostic
analysis, because the objective is to investigate the complete
available recordings.

### Signal quality statistics

For every recording and channel, the following descriptive statistics
are calculated before and after preprocessing:

- Mean amplitude.
- Population standard deviation.
- Minimum amplitude.
- Maximum amplitude.
- Peak-to-peak amplitude.
- Exact flat-channel indicator.

The population standard deviation is defined as:

$$
\sigma =
\sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2}
$$

where:

- $N$ is the number of samples.
- $x_i$ is the amplitude of an individual EEG sample.
- $\mu$ is the mean amplitude.
- $\sigma$ is the population standard deviation.

The implementation uses `numpy.std(..., ddof=0)`.

Peak-to-peak amplitude is defined as:

$$
A_{pp}=\max(x)-\min(x)
$$

A channel is classified as exactly flat when its peak-to-peak amplitude
equals zero.

This criterion detects completely constant signals but does not detect
all possible signal-quality problems, including intermittent flat
segments or weak electrode contact.

### Exploratory SD outlier detection

Unusually high or low standard deviations are identified using the
interquartile range (IQR).

$$
IQR=Q_3-Q_1
$$

The exploratory lower and upper boundaries are:

$$
L=Q_1-1.5IQR
$$

$$
U=Q_3+1.5IQR
$$

A recording-channel combination receives a low-SD flag when its
standard deviation is below the lower boundary and a high-SD flag
when its standard deviation is above the upper boundary.

The boundaries are calculated independently:

- For each EEG channel.
- For original and preprocessed signals.

These flags are descriptive statistical indicators.

They are not clinical EEG quality thresholds, confirmed artifact
labels, or automatic exclusion criteria.

### Quality assessment execution

From the repository root, with the Python virtual environment active:

```bash
python -m scripts.assess_signal_quality
```

The script:

1. Loads the project configuration.
2. Locates the segmented EEG dataset.
3. Prefers the converted Parquet dataset when available.
4. Loads each recording using the D2 loader.
5. Calculates original channel statistics.
6. Applies the D3 preprocessing pipeline.
7. Calculates preprocessed channel statistics.
8. Computes channel-specific IQR boundaries.
9. Identifies exploratory outliers.
10. Saves diagnostic CSV tables.

The script processes recordings individually instead of loading the
entire EEG dataset into memory simultaneously.

### Generated quality tables

The following files are generated under `results/diagnostics/`.

| File | Data rows | Description |
|---|---:|---|
| `signal_quality_channels.csv` | 960 | Detailed original and cleaned statistics for every recording-channel combination |
| `signal_quality_recordings.csv` | 240 | Recording-level lengths and per-channel standard deviations |
| `signal_quality_outliers.csv` | 114 | Recording-channel combinations with at least one exploratory quality flag |

The recording-level table has 16 columns.

| Column | Description |
|---|---|
| `recording` | Recording identifier |
| `subject` | Subject identifier |
| `experiment` | Experiment identifier |
| `session` | Session identifier |
| `raw_samples` | Number of original samples per channel |
| `raw_duration_s` | Original duration in seconds |
| `cleaned_samples` | Number of preprocessed samples per channel |
| `cleaned_duration_s` | Preprocessed duration in seconds |
| `T7_raw_std` | Original T7 standard deviation |
| `F8_raw_std` | Original F8 standard deviation |
| `Cz_raw_std` | Original Cz standard deviation |
| `P4_raw_std` | Original P4 standard deviation |
| `T7_cleaned_std` | Preprocessed T7 standard deviation |
| `F8_cleaned_std` | Preprocessed F8 standard deviation |
| `Cz_cleaned_std` | Preprocessed Cz standard deviation |
| `P4_cleaned_std` | Preprocessed P4 standard deviation |

This table directly satisfies the recording-length and per-channel
standard deviation requirement of D5.

### Dataset-wide quality assessment results

The complete assessment successfully processed all 240 recordings
and all 960 recording-channel combinations.

| Quality indicator | Result |
|---|---:|
| Recordings assessed | 240 |
| Recording-channel combinations | 960 |
| Original flat channels | 0 |
| Preprocessed flat channels | 0 |
| Original low-SD flags | 0 |
| Original high-SD flags | 87 |
| Preprocessed low-SD flags | 0 |
| Preprocessed high-SD flags | 33 |
| Unique flagged recording-channel combinations | 114 |
| Recordings containing at least one flag | 51 |
| Recordings excluded | 0 |

Repeated execution produced identical reported summary statistics.

### Recording duration distribution

The recording-duration analysis is consistent with the earlier D4
validation.

| Duration category | Recordings | Percentage |
|---|---:|---:|
| Exactly 120 seconds | 234 | 97.50% |
| Shorter than 120 seconds | 3 | 1.25% |
| Longer than 120 seconds | 3 | 1.25% |
| Total | 240 | 100% |

The six non-standard recording durations are:

| Recording | Original duration (s) |
|---|---:|
| `s03_ex06` | 119.520 |
| `s03_ex07` | 220.820 |
| `s05_ex05` | 200.570 |
| `s17_ex10` | 140.450 |
| `s19_ex01_s03` | 116.780 |
| `s20_ex01_s03` | 74.855 |

These observations support the configurable duration-cap methodology
implemented during D4.

The D5 duration histogram uses a logarithmic count axis to make the
rare duration exceptions visible.

The 119.520-second recording falls into the same histogram bin as the
nominal 120-second recordings. Exact duration counts should therefore
be obtained from the diagnostic tables rather than the histogram.

### Original channel variability

The following table summarizes the original per-recording channel
standard deviations, expressed in microvolts.

Each channel contains 240 observations.

| Channel | Mean SD | SD of SD values | Minimum | Q1 | Median | Q3 | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| T7 | 18.5522 | 14.1981 | 5.1452 | 9.3918 | 12.6439 | 22.0832 | 79.9294 |
| F8 | 22.1224 | 17.6601 | 5.4666 | 10.4219 | 15.2201 | 27.8331 | 126.0713 |
| Cz | 19.5681 | 16.8116 | 5.4112 | 8.7608 | 11.2255 | 25.7923 | 85.4791 |
| P4 | 19.1174 | 14.1687 | 5.5270 | 9.8129 | 13.1748 | 20.9053 | 74.0859 |

The column `SD of SD values` represents the sample standard deviation
across the 240 recording-level SD measurements, as reported by
`pandas.DataFrame.describe()`.

### Preprocessed channel variability

| Channel | Mean SD | SD of SD values | Minimum | Q1 | Median | Q3 | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| T7 | 5.3618 | 2.4253 | 3.1774 | 4.2908 | 5.0334 | 5.7408 | 31.8364 |
| F8 | 6.3877 | 4.5290 | 3.4094 | 4.7046 | 5.3346 | 6.4006 | 40.7244 |
| Cz | 5.4827 | 2.1071 | 3.0676 | 4.4216 | 5.2280 | 6.0330 | 26.7894 |
| P4 | 6.1457 | 2.7531 | 2.9257 | 4.3679 | 5.7651 | 7.0832 | 32.4487 |

The mean and median SD values decrease after preprocessing across all
four channels.

### Reduction in mean channel variability

The percentage reduction in mean channel SD is calculated as:

$$
R_{\sigma} =
100\left(
1-\frac{\overline{\sigma}_{cleaned}}
{\overline{\sigma}_{raw}}
\right)
$$

| Channel | Original mean SD (uV) | Cleaned mean SD (uV) | Reduction |
|---|---:|---:|---:|
| T7 | 18.5522 | 5.3618 | 71.10% |
| F8 | 22.1224 | 6.3877 | 71.13% |
| Cz | 19.5681 | 5.4827 | 71.98% |
| P4 | 19.1174 | 6.1457 | 67.85% |
| Overall | 19.8400 | 5.8445 | 70.54% |

The overall values are equally weighted means of the four channel
means. Each channel contains the same number of recordings.

These reductions describe changes in signal amplitude variability.

They must not be interpreted as percentages of noise removed.
Frequency-selective filtering may attenuate both unwanted components
and genuine physiological activity outside the selected passband.

### Reduction in median channel variability

| Channel | Original median SD (uV) | Cleaned median SD (uV) |
|---|---:|---:|
| T7 | 12.6439 | 5.0334 |
| F8 | 15.2201 | 5.3346 |
| Cz | 11.2255 | 5.2280 |
| P4 | 13.1748 | 5.7651 |

The median variability decreases across all four channels.

F8 exhibits the highest extreme cleaned standard deviation,
while P4 exhibits the highest cleaned median standard deviation.

These are distinct statistical properties.

The distributions are visualized using box plots with a shared
logarithmic vertical axis.

### Distribution of exploratory quality flags

| Channel | Original high-SD flags | Cleaned high-SD flags |
|---|---:|---:|
| T7 | 24 | 7 |
| F8 | 12 | 15 |
| Cz | 16 | 7 |
| P4 | 35 | 4 |
| Total | 87 | 33 |

The overall number of high-SD flags decreases by 54, corresponding
to a 62.07% reduction in the number of flags.

The overlap between the original and cleaned flagged populations is:

| Flag status | Recording-channel combinations |
|---|---:|
| Original only | 81 |
| Cleaned only | 27 |
| Both original and cleaned | 6 |
| Never flagged | 846 |
| Total | 960 |

Because the IQR boundaries are recalculated independently after
preprocessing, these differences do not directly quantify artifact
removal.

F8 accounts for 15 of the 33 cleaned high-SD flags (45.45%).

Although the mean F8 standard deviation decreases substantially,
its cleaned variability distribution retains several extreme values.

The increased number of F8 flags does not demonstrate that
preprocessing degraded the channel.

### Cleaned SD outlier boundaries

The approximate cleaned SD upper boundaries are calculated from
the reported channel-specific quartiles.

| Channel | Q1 (uV) | Q3 (uV) | Upper IQR boundary (uV) | Maximum cleaned SD (uV) |
|---|---:|---:|---:|---:|
| T7 | 4.2908 | 5.7408 | 7.9158 | 31.8364 |
| F8 | 4.7046 | 6.4006 | 8.9446 | 40.7244 |
| Cz | 4.4216 | 6.0330 | 8.4501 | 26.7894 |
| P4 | 4.3679 | 7.0832 | 11.1562 | 32.4487 |

These approximate boundaries are derived from rounded summary
statistics. The diagnostic CSV contains the boundaries calculated
from the full-precision values.

### Highest cleaned SD measurements

| Recording | Channel | Original SD (uV) | Cleaned SD (uV) |
|---|---|---:|---:|
| `s01_ex05` | F8 | 72.0059 | 40.7244 |
| `s01_ex06` | F8 | 114.5238 | 38.6628 |
| `s02_ex07` | P4 | 40.3941 | 32.4487 |
| `s02_ex07` | T7 | 39.9404 | 31.8364 |
| `s02_ex07` | F8 | 38.8773 | 30.5746 |
| `s03_ex02_s01` | F8 | 41.1222 | 29.4138 |
| `s02_ex07` | Cz | 33.5905 | 26.7894 |
| `s01_ex09` | F8 | 41.4445 | 25.2445 |
| `s01_ex08` | F8 | 25.1070 | 20.5574 |
| `s01_ex08` | T7 | 23.3779 | 19.8983 |

The highest cleaned SD measurements reveal repeated F8
variability in Subject 01 and elevated multichannel variability
in `s02_ex07`.

### Lowest cleaned SD measurements

| Recording | Channel | Original SD (uV) | Cleaned SD (uV) |
|---|---|---:|---:|
| `s17_ex07` | P4 | 23.4047 | 2.9257 |
| `s17_ex01_s03` | P4 | 46.3597 | 2.9526 |
| `s17_ex10` | P4 | 22.2068 | 3.0405 |
| `s17_ex01_s01` | P4 | 47.0097 | 3.0608 |
| `s20_ex02_s03` | Cz | 51.8897 | 3.0676 |
| `s17_ex09` | P4 | 22.3065 | 3.0683 |
| `s17_ex02_s01` | P4 | 33.8939 | 3.0959 |
| `s17_ex06` | P4 | 26.0869 | 3.1130 |
| `s17_ex02_s02` | P4 | 33.1828 | 3.1320 |
| `s18_ex01_s02` | P4 | 26.1365 | 3.1336 |

Eight of the ten lowest cleaned SD measurements belong to
the P4 channel of Subject 17.

None of these measurements represents an exactly flat signal.

### Investigation of unusual recordings

Three contrasting recording-quality patterns were selected for
individual visual investigation.

The existing D3 visualization script was reused:

```bash
python -m scripts.visualize_preprocessing --recording s01_ex05

python -m scripts.visualize_preprocessing --recording s02_ex07

python -m scripts.visualize_preprocessing --recording s17_ex07
```

Each execution generates original, preprocessed, before-and-after,
and PSD comparison figures.

#### Case A: S01_EX05 — F8-dominant transient disturbances

Recording `s01_ex05` corresponds to native music delivered through
in-ear stimulation.

Its F8 channel exhibits the highest cleaned SD among all 960
recording-channel combinations.

| Metric | Value |
|---|---:|
| Original F8 SD | 72.0059 uV |
| Cleaned F8 SD | 40.7244 uV |
| Dataset-wide cleaned F8 median | 5.3346 uV |
| Cleaned SD relative to median | 7.63x |
| F8 SD reduction | 43.44% |

Visual inspection reveals several intermittent high-amplitude
excursions, particularly in F8.

Prominent residual excursions are visible approximately around
19, 42, 47, 52, 107, and 113 seconds.

Some cleaned F8 excursions approach several hundred microvolts.

The PSD demonstrates attenuation of the original 50 Hz peak and
progressive suppression of high-frequency components.

Nevertheless, substantial low-frequency spectral power remains
inside the selected EEG passband.

Possible sources include ocular activity, muscle activity, electrode
movement, or other transient disturbances.

Their exact physiological or instrumental origin has not been
established.

#### Case B: S02_EX07 — Synchronized multichannel disturbance

Recording `s02_ex07` corresponds to neutral music delivered through
in-ear stimulation.

All four channels exhibit unusually high cleaned standard deviations.

| Channel | Original SD (uV) | Cleaned SD (uV) |
|---|---:|---:|
| T7 | 39.9404 | 31.8364 |
| F8 | 38.8773 | 30.5746 |
| Cz | 33.5905 | 26.7894 |
| P4 | 40.3941 | 32.4487 |

The dominant disturbance occurs approximately between 53 and
60 seconds and is visible in both the original and preprocessed
signals.

Its temporal synchronization across all four channels suggests a
possible shared source.

Potential explanations include movement, electrode disturbance,
shared reference effects, or other common interference.

The cause cannot be established from the available signals alone.

With the default D4 window length of 4 seconds and a stride of
2 seconds, five complete windows intersect the approximate
53–60-second interval.

The disturbance may therefore influence several overlapping
classification windows.

The exact affected interval and its contribution to total variance
have not been measured.

No windows are excluded automatically.

#### Case C: S17_EX07 — Low cleaned P4 variability

Recording `s17_ex07` corresponds to neutral music delivered through
in-ear stimulation.

Its P4 channel exhibits the lowest cleaned standard deviation among
all 960 recording-channel combinations.

| Metric | Value |
|---|---:|
| Original P4 SD | 23.4047 uV |
| Cleaned P4 SD | 2.9257 uV |
| Dataset-wide cleaned P4 median | 5.7651 uV |
| P4 SD reduction | 87.50% |

Visual inspection shows continuous low-amplitude fluctuations rather
than an exactly constant signal.

The original PSD contains prominent 50 Hz interference, which is
strongly attenuated after preprocessing.

Recognizable spectral structure near the alpha frequency range
remains visible.

Eight of the ten lowest cleaned SD measurements in the complete
dataset belong to the P4 channel of Subject 17.

This suggests a recurring subject-channel variability pattern.

The observation does not establish defective electrode contact or
justify automatic channel exclusion.

### Combined interpretation of unusual recordings

| Recording | Principal observation | Interpretation |
|---|---|---|
| `s01_ex05` | High cleaned F8 variability | Intermittent channel-dominant disturbances |
| `s02_ex07` | Elevated variability across all four channels | Possible synchronized multichannel disturbance |
| `s17_ex07` | Low cleaned P4 variability | Continuous low-amplitude signal after filtering |

The three investigations illustrate that standard deviation alone
cannot establish whether an EEG signal is suitable for classification.

High standard deviation can arise from residual transient disturbances.

Low standard deviation can arise from naturally lower amplitude
activity or attenuation of strong interference components.

The residual disturbances may influence amplitude-sensitive,
spectral, statistical, and connectivity features.

No automatic recording, channel, or window rejection is introduced.

### Filtered_Data reference comparison

The original dataset provides filtered EEG recordings in:

```text
data/raw/Filtered_Data/
```

The reference recordings contain the same four EEG channel names
as the segmented recordings, although their CSV column order differs.

The D2 loader standardizes the channel order before comparison.

For every selected recording, the spectral comparison script
verifies:

- Availability of both source CSV files.
- Valid and consecutive sample indices.
- Exact equality of the original and reference sample-index arrays.
- Matching signal dimensions.
- Compatible sampling frequencies.
- Finite numerical signal values.
- Identical spectral frequency grids.

The comparison uses full matched recordings without applying the
D4 duration cap.

### Filtering methodology comparison

The original dataset authors describe their filtering methodology
in the PhysioNet dataset documentation.

Dataset reference:

https://physionet.org/content/auditory-eeg/1.0.0/

| Parameter | Authors' filtering | Project preprocessing |
|---|---|---|
| Bandpass filter | Butterworth | Butterworth |
| Bandpass order parameter | 1 | 4 |
| Lower cutoff | 1 Hz | 1 Hz |
| Upper cutoff | 40 Hz | 45 Hz |
| Notch frequency | 50 Hz | 50 Hz |
| Notch quality factor | 30 | 30 |
| Linear detrending | Not established | Enabled |
| Forward-backward filtering | Not established | Enabled |

The project uses second-order-section forward-backward filtering.

For the project implementation, a Butterworth bandpass order
parameter of four produces an eighth-order single-pass bandpass
transfer function. Forward-backward application further modifies
the effective magnitude response.

Consequently, identical frequency responses are not expected.

The authors' filtered signals are treated as a comparative
reference rather than artifact-free ground truth.

### Selected reference recordings

Eight recordings were predefined for spectral comparison, covering
all eight experiment identifiers and eight different subjects.

| Recording | Experimental condition |
|---|---|
| `s01_ex01_s01` | Eyes-open rest |
| `s02_ex02_s01` | Eyes-closed rest |
| `s03_ex05` | In-ear native music |
| `s04_ex06` | In-ear non-native music |
| `s05_ex07` | In-ear neutral music |
| `s06_ex08` | Bone-conduction native music |
| `s07_ex09` | Bone-conduction non-native music |
| `s08_ex10` | Bone-conduction neutral music |

All eight matched recordings contain 24,000 samples per channel
and have a duration of 120 seconds.

The selection covers every experimental condition but is not
intended to represent a statistically exhaustive sample of the
complete dataset.

### Power spectral density estimation

Power spectral density is estimated using Welch's method with
identical parameters for the original, project-preprocessed,
and authors' filtered signals.

| Parameter | Value |
|---|---|
| Sampling frequency | 200 Hz |
| Window function | Hann |
| Segment length | 4 seconds |
| Samples per segment | 800 |
| Segment overlap | 50% |
| Overlapping samples | 400 |
| Segment detrending | Constant |
| Scaling | Density |
| Frequency resolution | 0.25 Hz |
| Frequency range | 0-100 Hz |
| Frequency bins | 401 |

The frequency-bin spacing is calculated as:

$$
\Delta f=\frac{f_s}{N_{segment}}
=\frac{200}{800}=0.25\text{ Hz}
$$

PSD is expressed in squared microvolts per hertz.

For a frequency band, integrated spectral power is calculated
using trapezoidal numerical integration:

$$
P_{band}=\int_{f_{low}}^{f_{high}}PSD(f)\,df
$$

### Spectral frequency bands

| Band | Frequency range (Hz) |
|---|---|
| Delta | 1-4 |
| Theta | 4-8 |
| Alpha | 8-13 |
| Beta | 13-30 |
| Gamma | 30-45 |
| Common nominal passband | 1-40 |
| Upper passband | 40-45 |
| Mains region | 49-51 |

The bands are integrated independently.

The diagnostic band definitions overlap in some regions and
should not be summed as eight mutually exclusive components.

### Relative spectral power

The relative spectral power difference between two signals is
expressed in decibels:

$$
\Delta P_{dB}
=10\log_{10}
\left(\frac{P_{ours}}{P_{authors}}\right)
$$

Interpretation:

- Positive values indicate greater power in the project signal.
- Negative values indicate lower power in the project signal.
- Zero indicates equal integrated spectral power.

The corresponding linear power ratio is:

$$
R=10^{\Delta P_{dB}/10}
$$

The percentage difference is:

$$
\Delta P_{\%}=100(R-1)
$$

Ratios involving zero spectral power are represented as undefined
values rather than being silently replaced with artificial
finite numbers.

### Spectral comparison execution

From the repository root:

```bash
python -m scripts.compare_filtered_data
```

To display the figures interactively:

```bash
python -m scripts.compare_filtered_data --show
```

Specific recordings can also be selected:

```bash
python -m scripts.compare_filtered_data \
    --recordings s01_ex01_s01 s02_ex02_s01
```

A custom selection can contain fewer than six recordings for
diagnostic purposes. The official D5 comparison uses eight.

A custom recording selection overwrites the spectral comparison
CSV. Rerun the default comparison before regenerating the official
dataset-wide summary figures.

### Reference comparison results

| Verification | Result |
|---|---:|
| Matched recordings | 8 |
| Channels per recording | 4 |
| Recording-channel comparisons | 32 |
| Frequency bands | 8 |
| Quantitative comparison rows | 256 |
| Undefined cleaned/reference power ratios | 0 |
| Sample-index mismatches | 0 |
| Individual PSD figures | 8 |

The quantitative results are saved to:

```text
results/diagnostics/filtered_data_comparison.csv
```

The CSV contains 256 data rows and 15 columns.

### Spectral comparison CSV schema

| Column | Description |
|---|---|
| `recording` | Recording identifier |
| `channel` | EEG channel |
| `samples` | Number of matched samples |
| `duration_s` | Recording duration |
| `sampling_frequency` | Sampling frequency in Hz |
| `sample_indices_match` | Sample-alignment verification |
| `band` | Diagnostic frequency band |
| `low_hz` | Lower band frequency |
| `high_hz` | Upper band frequency |
| `raw_power` | Integrated original spectral power |
| `cleaned_power` | Integrated project-preprocessed spectral power |
| `authors_power` | Integrated reference spectral power |
| `cleaned_vs_raw_db` | Project-preprocessed power relative to original power |
| `authors_vs_raw_db` | Reference power relative to original power |
| `cleaned_vs_authors_db` | Project-preprocessed power relative to reference power |

### Quantitative spectral differences

The following values represent the project's integrated spectral
power relative to the authors' filtered signals.

Each frequency band contains 32 recording-channel measurements.

| Frequency band | Median (dB) | Minimum (dB) | Maximum (dB) |
|---|---:|---:|---:|
| Delta | +1.444 | +1.092 | +1.647 |
| Theta | +0.054 | +0.038 | +0.080 |
| Alpha | +0.153 | +0.104 | +0.200 |
| Beta | +1.371 | +1.155 | +1.640 |
| Gamma | +3.744 | +3.669 | +3.770 |
| Common passband | +0.777 | +0.332 | +1.419 |
| Upper passband | +3.198 | +3.074 | +3.263 |
| Mains region | -3.859 | -4.093 | -3.465 |

Repeated execution produced identical reported summary statistics.

### Relative spectral power interpretation

| Frequency band | Median difference (dB) | Approximate relative power |
|---|---:|---:|
| Delta | +1.444 | 139.4% |
| Theta | +0.054 | 101.3% |
| Alpha | +0.153 | 103.6% |
| Beta | +1.371 | 137.1% |
| Gamma | +3.744 | 236.8% |
| Common passband | +0.777 | 119.6% |
| Upper passband | +3.198 | 208.8% |
| Mains region | -3.859 | 41.1% |

The authors' integrated spectral power is used as the
100% comparative reference.

The percentages are calculated from the reported median dB
ratios. They are not arithmetic means of the individual
linear power ratios.

### Scientific interpretation of spectral differences

#### Theta and alpha bands

The theta and alpha bands exhibit the closest agreement between
the two filtering pipelines.

The median theta difference is +0.054 dB, corresponding to
approximately 1.3% greater spectral power.

The median alpha difference is +0.153 dB, corresponding to
approximately 3.6% greater spectral power.

Individual PSD figures show preservation of similar spectral
peaks within these regions.

#### Delta band

The project retains approximately 39.4% more delta-band power
at the median.

Differences near the lower cutoff are consistent with the
different filter orders and effective filtering responses.

#### Beta band

The median beta-band difference is +1.371 dB, corresponding to
approximately 37.1% greater spectral power.

This is consistent with the earlier and more gradual attenuation
expected from the authors' lower-order bandpass filter.

#### Gamma and upper passband

The gamma band exhibits the largest positive spectral difference.

The median difference of +3.744 dB corresponds to approximately
2.37 times the authors' gamma-band power.

The 40-45 Hz region exhibits a median difference of +3.198 dB.

These differences are consistent with the different upper cutoff
frequencies and filter responses.

Greater retained gamma-band power does not establish greater
preservation of genuine neural activity, because unwanted
components may also occupy this frequency region.

#### Common nominal passband

The median difference within 1-40 Hz is +0.777 dB.

This corresponds to approximately 19.6% greater integrated
spectral power relative to the authors' filtered recordings.

The result indicates broad descriptive spectral consistency,
with systematic differences across individual frequency bands.

#### Mains-frequency region

The median difference within 49-51 Hz is -3.859 dB.

The project retains approximately 41.1% of the authors' spectral
power in this region, corresponding to approximately 58.9%
lower integrated power.

This reflects the combined frequency response of the notch and
bandpass filters rather than the isolated notch-filter response.

#### High-frequency stopband

Visual inspection of all eight PSD comparison figures reveals
steeper high-frequency attenuation in the project pipeline.

This behavior is consistent with its higher-order bandpass filter
and forward-backward filtering implementation.

Extremely small stopband PSD estimates should not be interpreted
as precise measurements of residual physiological activity.

Numerical precision, filtering boundaries, and spectral estimation
effects can influence these values.

Filter differences provide plausible explanations for the observed
spectral differences but do not constitute an independently measured
transfer function of the authors' filtering implementation.

### Individual spectral figure review

All eight individual reference comparison figures were visually
inspected.

Across the selected recordings:

- Theta and alpha spectral structures are closely aligned between
  the two filtering pipelines.
- The project pipeline generally retains more beta and gamma power.
- Both pipelines attenuate the original 50 Hz spectral peaks.
- The project pipeline exhibits stronger high-frequency stopband
  attenuation.

The individual visual observations are consistent with the
quantitative spectral comparison results.

The comparison does not establish formal statistical equivalence
or superiority of either filtering methodology.

### Scientific visualizations

The dataset-wide visualization script is executed after the
quality assessment and reference comparison scripts.

```bash
python -m scripts.visualize_signal_quality
```

To display the figures interactively:

```bash
python -m scripts.visualize_signal_quality --show
```

The generated figures are stored in:

```text
results/figures/quality/
```

Five dataset-wide figures are generated.

| Figure | Purpose |
|---|---|
| `recording_duration_distribution.png` | Recording duration distribution and rare exceptions |
| `channel_sd_distribution.png` | Original and cleaned channel SD distributions |
| `cleaned_sd_heatmap.png` | Cleaned variability for all recordings and channels |
| `sd_outlier_counts.png` | Channel-specific exploratory quality flags |
| `filtered_band_power_difference.png` | Distribution of spectral differences relative to Filtered_Data |

The heatmap uses the transformation:

$$
z=\log_{10}(1+\sigma)
$$

This compresses the visualization's dynamic range without
modifying the EEG signals or their stored statistics.

The heatmap provides an overview of all 960 recording-channel
combinations and highlights recurring subject-channel patterns.

The spectral difference box plots summarize the 32 recording-channel
measurements within each diagnostic frequency band.

Their boxes and whiskers represent descriptive distributions,
not confidence intervals.

Eight additional PSD comparison figures are generated by the
reference comparison script.

```text
s01_ex01_s01_filtered_comparison.png
s02_ex02_s01_filtered_comparison.png
s03_ex05_filtered_comparison.png
s04_ex06_filtered_comparison.png
s05_ex07_filtered_comparison.png
s06_ex08_filtered_comparison.png
s07_ex09_filtered_comparison.png
s08_ex10_filtered_comparison.png
```

All 13 D5 figures were generated successfully using 300 DPI export
settings and visually inspected.

The three targeted recording investigations also generated
12 figures using the existing D3 visualization script.

### Complete D5 execution sequence

With the dataset available and the virtual environment active:

```bash
python -m scripts.assess_signal_quality

python -m scripts.compare_filtered_data

python -m scripts.visualize_signal_quality
```

The three commands reproduce the complete D5 diagnostic analysis.

The authors' Filtered_Data CSV files must be available locally
for the reference comparison.

### Automated unit tests

The D5 unit tests use controlled synthetic signals and temporary
CSV files.

They do not require the complete EEG dataset.

Execute:

```bash
python -m pytest tests/test_signal_quality.py -v
```

| Test category | Tests passed |
|---|---:|
| Channel statistics and input validation | 11 |
| IQR calculation and validation | 6 |
| Outlier detection | 3 |
| PSD estimation | 4 |
| Spectral band power | 3 |
| Power ratios | 7 |
| Sample-index validation and alignment | 4 |
| Total | 38 |

Verified local result:

```text
38 passed in 0.79s
```

The tests verify descriptive statistics, exact flat-channel
detection, channel-specific outlier boundaries, preservation
of inputs, known-frequency PSD estimation, numerical band-power
integration, decibel ratios, and sample-index alignment.

### Combined regression testing

The D5 implementation was also tested together with the previously
implemented project components.

```bash
python -m pytest -v --ignore=tests/test_metrics.py
```

| Component | Passed tests |
|---|---:|
| D2 - Dataset loading | 9 |
| D3 - EEG preprocessing | 15 |
| D4 - EEG windowing | 39 |
| D5 - Signal quality | 38 |
| E1 - Subject-wise cross-validation | 11 |
| Total | 112 |

Verified local result:

```text
112 passed, 2 warnings in 4.70s
```

The two warnings originate from intentional invalid-split tests
in the E1 cross-validation implementation.

At the time of this validation, `tests/test_metrics.py` was
excluded because the corresponding E2 metrics implementation
had not yet been published.

This is a temporary validation limitation rather than a failure
of the D5 implementation.

Unrestricted project-wide regression testing must be repeated
once the E2 dependency is available.

The 74-test result documented in D4 describes an earlier validation
state, before the incomplete E2 tests were added.

### Generated output inventory

```text
results/
├── diagnostics/
│   ├── signal_quality_channels.csv
│   ├── signal_quality_recordings.csv
│   ├── signal_quality_outliers.csv
│   └── filtered_data_comparison.csv
└── figures/
    └── quality/
        ├── channel_sd_distribution.png
        ├── cleaned_sd_heatmap.png
        ├── filtered_band_power_difference.png
        ├── recording_duration_distribution.png
        ├── sd_outlier_counts.png
        ├── s01_ex01_s01_filtered_comparison.png
        ├── s02_ex02_s01_filtered_comparison.png
        ├── s03_ex05_filtered_comparison.png
        ├── s04_ex06_filtered_comparison.png
        ├── s05_ex07_filtered_comparison.png
        ├── s06_ex08_filtered_comparison.png
        ├── s07_ex09_filtered_comparison.png
        └── s08_ex10_filtered_comparison.png
```

Generated diagnostic tables and figures are excluded from Git
through `.gitignore`.

The source scripts are intended for version control so that
the analysis can be reproduced locally.

The original EEG recordings are never overwritten.

### Scientific limitations

The D5 results should be interpreted with the following
limitations:

1. Standard deviation measures amplitude variability rather
   than directly measuring signal noise or artifact burden.

2. Exact flat-channel detection does not identify intermittent
   flat segments or all forms of electrode malfunction.

3. IQR flags are exploratory, dataset-relative statistical
   indicators rather than clinical quality thresholds.

4. Original and cleaned IQR boundaries are calculated
   independently. Changes in flag counts do not directly
   quantify artifact removal.

5. The precise origin of the suspected transient disturbances
   has not been established.

6. Frequency-selective filtering cannot reliably separate
   physiological activity from unwanted components occupying
   the same frequency bands.

7. The authors' filtered recordings are comparative references,
   not artifact-free ground truth.

8. The eight-recording comparison is descriptive and does not
   establish formal statistical equivalence across the dataset.

9. Spectral agreement does not establish identical phase
   characteristics, time-domain waveforms, or classification
   performance.

10. Recording-channel measurements from the same participant
    are not statistically independent observations.

11. D5 uses complete recordings. Its statistics do not
    necessarily describe only the intervals retained after
    the D4 duration cap.

12. Dataset-wide quality statistics are used only for
    descriptive investigation. They must not be converted into
    data-dependent classifier exclusion rules without appropriate
    leakage controls and scientific justification.

### Implications for feature extraction and classification

Residual high-amplitude disturbances may influence features such as:

- Signal variance and standard deviation.
- Root mean square amplitude.
- Hjorth parameters.
- Integrated spectral band power.
- Spectral entropy.
- Inter-channel connectivity measures.

Overlapping classification windows may contain repeated portions
of the same disturbance.

Subject-specific amplitude variability is also relevant to
the subsequent resting-state feature normalization stage.

Per-subject resting-state normalization may account for some
baseline differences between participants, but it does not
automatically eliminate artifacts.

The D5 analysis does not establish whether artifact rejection
or additional preprocessing would improve classification accuracy.

Such changes require separate experimental evaluation and
appropriate subject-wise leakage controls.

### Baseline pipeline decision

The D5 investigation supports retaining the agreed baseline
preprocessing and windowing configuration:

| Component | Baseline decision |
|---|---|
| EEG channels | Retain T7, F8, Cz, and P4 |
| Sampling frequency | Retain 200 Hz |
| Notch filter | Retain 50 Hz, Q=30 |
| Bandpass filter | Retain 1-45 Hz |
| Butterworth order parameter | Retain 4 |
| Duration cap | Retain 120 seconds |
| Window length | Retain 4 seconds |
| Window overlap | Retain 50% |
| Recordings | Retain all 240 |
| Automatic artifact rejection | Not introduced |
| Resting-state normalization | Separate D6 implementation |
| EMD | Separate D7 investigation |

D5 remains a diagnostic component and does not introduce
changes to the production preprocessing interface.

### Final D5 validation summary

| Deliverable | Verified result |
|---|---:|
| Recordings assessed | 240/240 |
| Recording-channel combinations | 960 |
| Exactly flat channels | 0 |
| Original high-SD flags | 87 |
| Preprocessed high-SD flags | 33 |
| Unique flagged channel combinations | 114 |
| Recordings containing flags | 51 |
| Overall reduction in mean channel SD | 70.54% |
| Targeted unusual-recording investigations | 3 |
| Matched reference recordings | 8 |
| Required reference recordings | At least 6 |
| Spectral comparison rows | 256 |
| Undefined cleaned/reference power ratios | 0 |
| Diagnostic CSV files | 4 |
| D5 scientific figures | 13 |
| D5 unit tests passed | 38/38 |
| Regression tests passed, excluding E2 | 112/112 |
| Recordings excluded | 0 |

Both official D5 scientific acceptance criteria have been
satisfied:

- Recording lengths and per-channel standard deviations are
  available for all 240 recordings, with unusual signals
  investigated.

- The project's spectra have been compared against the authors'
  Filtered_Data for eight matched recordings, with systematic
  spectral differences quantified and scientifically interpreted.



---

## Per-subject resting-state feature normalisation (D6)

### Objective

EEG feature distributions may differ between participants
because of physiological variability, recording conditions,
electrode contact, and other factors.

D6 implements participant-specific resting-state feature
normalisation.

Instead of representing auditory EEG windows only through
their absolute extracted feature values, each feature is
expressed relative to the resting reference distribution
of the same participant.

The objectives are to:

- Account for participant-specific resting feature levels.
- Account for participant-specific resting feature variability.
- Express feature values as standardised deviations from rest.
- Estimate reference statistics independently for each participant.
- Prevent auditory observations from influencing resting references.
- Prevent reference statistics from being shared between participants.
- Support controlled experiments with and without normalisation.
- Preserve the existing B3 feature-table interface.
- Maintain compatibility with subject-wise classification.

Successful mathematical normalisation does not automatically
establish improved classification accuracy.

Its effectiveness must be evaluated using actual EEG features
and the agreed classification experiments.

### Position within the processing pipeline

The intended auditory classification workflow is:

```text
Original EEG recordings
        |
        v
Dataset loading (D2)
        |
        v
Continuous EEG preprocessing (D3)
        |
        v
Optional EMD preprocessing (D7)
        |
        v
Duration cap and windowing (D4)
        |
        v
Feature extraction (BME)
        |
        v
Complete feature table including resting recordings
        |
        v
Per-subject resting-state normalisation (D6)
        |
        v
Auditory classification problem selection
        |
        v
Subject-wise nested cross-validation (E1)
        |
        v
Training-fold scaling and feature selection
        |
        v
Classifier training and prediction
        |
        v
Evaluation metrics (E2)
```

D6 operates on extracted numerical features rather than
continuous EEG voltage samples.

The resting feature table must remain available when D6
reference statistics are calculated.

Selecting auditory experiments before calculating the
resting references would remove the required calibration data.

The workflow above describes the intended integration for
auditory classification problems A, B, and C.

The resting-state control and drift experiments require
separate consideration of their calibration protocols.

D5 remains an independent signal-quality diagnostic stage
rather than an additional mandatory transformation.

Production pipeline integration will be completed during D8.

### Distinction between normalisation procedures

Three different operations must not be confused.

| Operation | Processing level | Purpose |
|---|---|---|
| Linear detrending | Continuous EEG | Remove fitted constant offsets and linear trends |
| Resting-state feature normalisation | Extracted feature table | Express features relative to the same participant's resting EEG |
| Classifier-level standardisation | Machine-learning pipeline | Scale features using statistics fitted within training folds |

D6 does not replace the existing D3 preprocessing
implementation.

D6 also does not replace the StandardScaler operation
inside the classification pipeline.

Classifier-level scaling and feature selection must
continue to be fitted exclusively using the appropriate
training-fold observations.

Additional continuous-signal baseline removal has not
been introduced during D6.

Its methodological definition remains subject to further
clarification.

### Implementation

The D6 implementation is provided through the following files.

| File | Responsibility |
|---|---|
| `src/preprocess/normalization.py` | Core resting-state feature normalisation |
| `tests/test_normalization.py` | Automated unit and acceptance tests |
| `scripts/validate_normalization.py` | Full-size synthetic feature-table validation |
| `scripts/visualize_normalization.py` | Reproducible diagnostic visualisations |
| `configs/default.yaml` | Normalisation configuration |
| `.gitignore` | Exclusion of generated normalisation figures |

No additional external Python dependencies are required.

The implementation and diagnostics use the existing NumPy,
Pandas, PyYAML, PyArrow, Matplotlib, and pytest dependencies.

### Public function interfaces

The implementation provides three public functions.

```python
compute_rest_statistics(
    table,
    feature_columns,
    rest_experiments=None,
)
```

This function calculates participant-specific resting means
and population standard deviations.

It returns two Pandas DataFrames indexed by participant,
with the selected feature names as columns.

```python
rest_normalise(
    table,
    feature_columns,
    rest_experiments=None,
)
```

This function applies resting-state feature normalisation.

It returns a feature table with the same shape, metadata,
row ordering, column ordering, and index as the input.

```python
normalise_features(
    table,
    feature_columns,
    config,
)
```

This function provides the configuration-controlled
entry point for normalisation.

When normalisation is disabled, an independent copy of
the original feature table is returned.

The default resting experiment identifiers are 1 and 2.

Using `None` as the Python default argument avoids
a mutable default list while preserving the agreed
B3 resting-reference behaviour.

### Feature-table structure

The implementation follows the B3 feature-table contract.

The first five columns identify individual EEG windows.

| Metadata column | Description |
|---|---|
| `subject` | Participant identifier |
| `experiment` | Experimental recording identifier |
| `condition` | Experimental condition |
| `session` | Recording session identifier |
| `window` | Window identifier within a recording |

All remaining columns represent extracted numerical features.

Feature names follow the agreed convention:

```text
family__location__detail
```

Examples include:

```text
abspower__T7__alpha
relpower__Cz__theta
stats__F8__std
wpli__T7-F8__beta
```

D6 supports the complete feature representation or an
explicitly selected subset of feature columns.

The original metadata and unselected feature columns
remain unchanged.

### Resting reference recordings

The default reference consists of experiments EX01 and EX02.

| Experiment | Recording condition | Used to estimate resting references |
|---|---|---|
| EX01 | Resting EEG, eyes open | Yes |
| EX02 | Resting EEG, eyes closed | Yes |
| EX05 | Auditory recording | No |
| EX06 | Auditory recording | No |
| EX07 | Auditory recording | No |
| EX08 | Auditory recording | No |
| EX09 | Auditory recording | No |
| EX10 | Auditory recording | No |

All available resting windows belonging to the configured
reference experiments are pooled separately for each participant.

Each resting window receives equal weight.

The method does not assign equal weight independently
to every recording, session, or resting condition.

Consequently, a longer recording may contribute more windows
to the resting reference than a shorter recording.

Overlapping windows are included in the descriptive
reference calculation.

The resulting means and standard deviations must not
be interpreted as statistics estimated from independent
physiological observations.

### Mathematical formulation

Let:

- s denote a participant.
- f denote an extracted numerical feature.
- R_s denote the resting windows belonging to participant s.
- N_s denote the number of available resting windows.
- x_i,f denote feature f measured in window i.

The participant-specific resting feature mean is:

$$
\mu_{s,f}
=
\frac{1}{N_s}
\sum_{i \in R_s} x_{i,f}
$$

The participant-specific resting population standard
deviation is:

$$
\sigma_{s,f}
=
\sqrt{
\frac{1}{N_s}
\sum_{i \in R_s}
(x_{i,f}-\mu_{s,f})^2
}
$$

The normalised feature value is:

$$
z_{i,f}
=
\frac{x_{i,f}-\mu_{s,f}}{\sigma_{s,f}}
$$

Each participant and feature has an independent
resting reference.

The implementation uses population standard deviation,
corresponding to:

```python
ddof=0
```

For nonconstant resting features, the resulting resting
distribution has approximately zero mean and unit
population standard deviation.

Auditory observations are transformed using the same
participant-specific resting reference.

Their resulting means and standard deviations are
not constrained to zero and one.

### Numerical example

Consider two participants with different absolute
feature magnitudes.

| Measurement | Participant 1 | Participant 2 |
|---|---:|---:|
| First resting value | 8 | 24 |
| Second resting value | 12 | 36 |
| Resting mean | 10 | 30 |
| Resting population SD | 2 | 6 |
| Auditory feature value | 14 | 42 |
| Normalised auditory feature | 2 | 2 |

Although the absolute auditory feature values differ,
both observations are two resting standard deviations
above their respective participant-specific means.

This example illustrates the mathematical purpose of
D6 and does not represent measured physiological EEG
results.

### Reference estimation

The implementation first identifies the resting observations.

```python
rest_mask = table["experiment"].isin(rest_experiments)
```

Only observations matching the configured reference
experiment identifiers contribute to the reference
statistics.

The selected observations are then grouped independently
by participant.

```python
grouped = rest.groupby(
    "subject",
    sort=False,
    observed=True,
)[feature_columns]
```

Resting means and standard deviations are calculated using:

```python
means = grouped.mean()

standard_deviations = grouped.std(ddof=0)
```

Auditory observations do not contribute to these
calculations under the default configuration.

The `condition` column is not used to estimate
resting reference statistics.

The `experiment` column identifies the calibration
recordings and must contain the correct experiment
identifiers.

### Participant-specific transformation

The computed reference statistics are aligned with each
feature-table row using its participant identifier.

```python
subjects = table["subject"].to_numpy()

row_means = means.reindex(subjects).to_numpy()

row_standard_deviations = (
    safe_standard_deviations
    .reindex(subjects)
    .to_numpy()
)
```

The numerical transformation is performed independently
for every selected feature value.

```python
normalised_values = (
    values - row_means
) / row_standard_deviations
```

The transformed features are assigned to a copy of the
original feature table.

The operation does not modify the original input table.

### Zero resting standard deviation

A resting feature may have exactly zero standard deviation
if its value is constant across the available resting windows.

Direct division by zero would produce undefined or
infinite normalised values.

The implementation therefore uses the following safeguard:

```python
safe_standard_deviations = standard_deviations.mask(
    standard_deviations == 0.0,
    1.0,
)
```

The actual resting standard deviation remains zero
in the reference statistics.

Only the denominator used for transformation is replaced.

For a constant resting feature, the transformation becomes:

$$
x_{\mathrm{corrected}} = x - \mu_{\mathrm{rest}}
$$

This fallback produces a mean-centred feature rather
than a genuine unit-variance z-score.

The transformed resting values remain constant and
have zero standard deviation.

The fallback is an explicit engineering decision used
to preserve the feature-table structure and avoid
undefined numerical output.

It does not establish that constant resting features
are physiologically informative.

Very small nonzero resting standard deviations may
still produce large normalised values.

No arbitrary minimum-SD threshold or feature clipping
has been introduced.

Such behaviour must be evaluated when actual EEG
features become available.

### Missing resting references

Every participant included in an enabled normalisation
operation must have an available resting reference.

If a participant has no matching resting observations,
the implementation raises an informative ValueError.

It does not substitute:

- Another participant's resting statistics.
- Dataset-wide resting statistics.
- Auditory feature statistics.
- Artificial reference values.

When normalisation is disabled, no resting reference
is required.

This permits controlled non-normalised experiments.

### Input validation

The implementation validates the feature table before
calculating reference statistics.

| Validation requirement | Behaviour |
|---|---|
| Pandas DataFrame input | Required |
| Nonempty table | Required |
| Unique column names | Required |
| Required metadata columns | Required |
| Missing metadata | Rejected |
| Nonempty feature selection | Required |
| Duplicate feature selection | Rejected |
| Metadata selected as features | Rejected |
| Missing feature columns | Rejected |
| Nonnumerical features | Rejected |
| Boolean features | Rejected |
| Complex-valued features | Rejected |
| NaN or infinite selected features | Rejected |
| Nonempty resting experiment selection | Required |
| Missing participant reference | Rejected |
| Non-finite reference statistics | Rejected |
| Non-finite transformed values | Rejected |

Selected numerical features are processed using
float64 numerical precision.

Integer-valued numerical features produce floating-point
normalised outputs.

No automatic imputation is performed.

### Data preservation

The normalisation interface preserves:

- The number of rows.
- The number of columns.
- Metadata values.
- Metadata column types.
- Original row order.
- Original column order.
- Original DataFrame index.
- Unselected feature columns.
- The original input DataFrame.

The implementation supports shuffled rows, nonconsecutive
indices, and duplicate DataFrame index values.

Duplicate DataFrame indices do not imply that duplicate
experimental metadata combinations are valid.

The full-size integration validation separately checks
for duplicate metadata combinations.

### Configuration

D6 introduces one additional configuration key.

```yaml
features:
  bands:
    delta: [1, 4]
    theta: [4, 8]
    alpha: [8, 13]
    beta: [13, 30]
    gamma: [30, 45]
  rest_experiments: [1, 2]
  rest_normalise: true
```

| Configuration key | Meaning |
|---|---|
| `features.rest_experiments` | Experiment identifiers defining the resting reference |
| `features.rest_normalise` | Enable or disable resting-state feature normalisation |

The default project configuration enables resting-state
normalisation when the D6 configuration-controlled
function is called.

For non-normalised ablation experiments, use:

```yaml
features:
  rest_normalise: false
```

Only the relevant setting should be changed in the
complete configuration file.

The other feature, preprocessing, windowing,
cross-validation, model, and permutation settings
must be preserved.

The normalisation switch must be a Boolean value.

Quoted strings such as `"true"` and `"false"` are
not accepted as Boolean configuration values.

The configuration key does not independently trigger
normalisation without a corresponding function call.

Automatic execution through the production run command
remains part of D8 integration.

### Configuration-controlled usage

The following example uses the full-size synthetic
integration feature table.

```python
import pandas as pd
import yaml

from src.preprocess.normalization import (
    METADATA_COLUMNS,
    normalise_features,
)

with open("configs/default.yaml") as file:
    config = yaml.safe_load(file)

table = pd.read_parquet(
    "data/stub/processed/features_integration.parquet"
)

feature_columns = [
    column
    for column in table.columns
    if column not in METADATA_COLUMNS
]

normalised = normalise_features(
    table,
    feature_columns,
    config,
)

print(table.shape)
print(normalised.shape)
```

The feature table must include the configured resting
reference recordings when normalisation is enabled.

The function returns the transformed table without
overwriting the original Parquet file.

### Reference-statistics usage

Reference statistics can also be inspected independently
of the normalisation transformation.

```python
from src.preprocess.normalization import (
    compute_rest_statistics,
)

means, standard_deviations = compute_rest_statistics(
    table,
    feature_columns,
    rest_experiments=[1, 2],
)

print(means.shape)
print(standard_deviations.shape)
```

For the complete synthetic integration feature table,
the reference matrix dimensions are:

```text
(20, 170)
(20, 170)
```

These dimensions correspond to 20 participants
and 170 numerical features.

### Independence safeguards

D6 reference estimation is designed to satisfy two
explicit independence requirements.

#### Stimulation independence

Changing auditory stimulation feature values must not
change any participant's resting mean or standard deviation.

Only observations from the configured resting experiments
contribute to reference estimation.

#### Participant independence

Changing the resting or auditory feature values belonging
to one participant must not change another participant's
resting reference statistics.

Reference calculations are grouped by participant.

No shared dataset-wide resting mean or standard deviation
is used.

#### Condition-label independence

Changing the `condition` metadata values does not
change the calculated resting reference statistics.

The resting reference is selected through experiment
identifiers rather than the `condition` column.

These identifiers must refer to the intended resting
calibration recordings.

Condition-label independence does not establish that
every evaluation protocol is automatically free from
data leakage.

### Subject-wise evaluation considerations

The project's auditory classification experiments use
subject-wise nested cross-validation.

D6 reference statistics can be calculated independently
for each participant without sharing statistics across
training and held-out participants.

However, applying D6 to a held-out participant requires
the availability of that participant's resting EEG features.

Therefore, the auditory evaluation protocol must explicitly
assume participant-specific resting calibration is available
at inference time.

This is different from a protocol in which the held-out
participant provides no calibration recordings.

Under the latter protocol, participant-specific resting
normalisation cannot be applied in its current form.

The existing classifier-level scaling and feature-selection
operations remain inside the machine-learning pipeline
and must be fitted using training-fold observations only.

### Resting-state control and drift experiments

The resting-state control and drift experiments use
resting EEG observations as classification inputs.

Applying reference statistics calculated from the same
evaluation observations can introduce information from
the evaluation data into the preprocessing procedure.

Consequently, the auditory calibration protocol must
not automatically be reused for these experiments.

An appropriate independently available reference,
or a non-normalised experimental configuration,
must be considered separately.

The final protocol remains subject to team agreement.

### Automated unit tests

The D6 test suite is implemented in:

```text
tests/test_normalization.py
```

The automated tests use deterministic synthetic feature
tables with analytically known expected results.

The test suite covers:

- Known resting means.
- Known resting population standard deviations.
- Known normalised feature values.
- Zero normalised resting means.
- Unit normalised resting standard deviations.
- Alternative resting experiment selection.
- Equal weighting of resting windows.
- Stimulation independence.
- Participant independence.
- Condition-label independence.
- Independent feature transformations.
- Zero-SD fallback behaviour.
- Single-window resting references.
- Missing resting reference errors.
- Shape and metadata preservation.
- Original input preservation.
- Row and column order preservation.
- Shuffled rows and custom indices.
- Duplicate DataFrame indices.
- Feature-subset normalisation.
- Integer-to-floating-point transformation.
- Invalid input handling.
- Non-finite input and output detection.
- Enabled and disabled configuration modes.
- Default project configuration compatibility.

Execute:

```bash
python -m pytest tests/test_normalization.py -v
```

Verified result on 2026-12-10:

```text
61 passed in 0.50s
```

All 61 collected tests passed.

### Official D6 acceptance tests

The mandatory D6 acceptance requirements are verified
through the following dedicated tests.

```bash
python -m pytest \
    tests/test_normalization.py::test_stimulation_does_not_change_rest_statistics \
    tests/test_normalization.py::test_other_subject_does_not_change_rest_statistics \
    tests/test_normalization.py::test_normalisation_enabled \
    tests/test_normalization.py::test_normalisation_disabled \
    -v
```

Verified result:

```text
4 passed in 0.20s
```

| Acceptance criterion | Result |
|---|---|
| Resting reference unaffected by auditory data changes | PASS |
| Resting reference unaffected by another participant | PASS |
| Normalisation enabled through configuration | PASS |
| Normalisation disabled through configuration | PASS |

These four acceptance tests are included within the
61-test D6 suite.

They are executed separately to provide explicit
verification of the official task requirements.

### Complete regression testing

The complete project test suite was executed after
introducing the D6 implementation.

```bash
python -m pytest -v
```

Verified result on 2026-12-10:

```text
189 passed, 2 warnings in 4.86s
```

| Component | Tests passed |
|---|---:|
| D2 — Dataset loading | 9 |
| D3 — EEG preprocessing | 15 |
| D4 — Windowing | 39 |
| D5 — Signal quality assessment | 38 |
| D6 — Resting-state normalisation | 61 |
| E1–E3 — Evaluation and classification | 27 |
| Total | 189 |

The previous complete regression baseline contained
128 passing tests.

D6 increased the automated test suite by 61 cases.

All previous tests continued to pass.

The two warnings originated from intentionally invalid
KFold splitting strategies used to test the evaluation
module's subject-wise leakage safeguards.

The warnings state:

```text
UserWarning: The groups parameter is ignored by KFold
```

The corresponding leakage-detection tests passed.

No regression was detected in the existing tested
loading, preprocessing, windowing, quality assessment,
or evaluation functionality.

### Full-size synthetic feature-table validation

Unit tests establish mathematical correctness and
robustness using controlled feature tables.

A separate full-size validation was performed to
evaluate D6 at the intended project scale.

The validation uses:

```text
data/stub/processed/features_integration.parquet
```

This synthetic integration feature table was generated
by the project's walkthrough notebook.

Its recording metadata reflects the actual recording
inventory and windowing structure.

Its numerical feature values are synthetic.

Therefore, the validation demonstrates software
correctness and integration compatibility rather than
physiological EEG findings.

The input table contains:

| Property | Verified value |
|---|---:|
| Participants | 20 |
| Total windows | 14,134 |
| Resting windows | 7,055 |
| Auditory windows | 7,079 |
| Metadata columns | 5 |
| Numerical features | 170 |
| Total columns | 175 |
| Total numerical feature values | 2,402,780 |

The input and output table dimensions are both:

```text
(14134, 175)
```

### Full-size validation execution

If the synthetic integration feature table is not
available, execute the project walkthrough notebook
to generate it.

Then run the validation from the repository root:

```bash
python -m scripts.validate_normalization
```

The validation script performs the following checks:

1. Input feature-table structure and numerical integrity.
2. Participant-specific resting reference estimation.
3. Independent NumPy reference verification.
4. Full-table normalisation.
5. Metadata, shape, index, and input preservation.
6. Independent verification of every transformed value.
7. Post-normalisation resting mean and SD verification.
8. Stimulation independence.
9. Participant independence.
10. Condition-label independence.
11. Enabled and disabled configuration behaviour.
12. Diagnostic CSV generation.

The validation uses both absolute and relative numerical
tolerances of 1e-10 for floating-point comparisons.

The independence checks require exact equality of the
relevant reference statistics.

### Participant-level reference availability

The full-size synthetic table contains resting and
auditory windows for all 20 participants.

| Participants | Resting windows per participant | Auditory windows per participant |
|---|---:|---:|
| 01–02 | 354 | 354 |
| 03 | 354 | 353 |
| 04–18 | 354 | 354 |
| 19 | 352 | 354 |
| 20 | 331 | 354 |

Overall totals are:

| Window category | Count |
|---|---:|
| Resting windows | 7,055 |
| Auditory windows | 7,079 |
| Total windows | 14,134 |

The reduced window counts for participants 03, 19,
and 20 are consistent with the shorter recording
durations documented during D4.

Every participant has an available resting reference.

No participant or feature is excluded by D6.

The number of available overlapping windows does not
represent the number of independent observations.

### Resting reference statistics

The implementation calculates one resting mean and
one resting population standard deviation for every
participant-feature combination.

The reference matrices both have dimensions:

```text
20 participants x 170 features
```

The resulting reference statistics are:

| Metric | Verified value |
|---|---:|
| Resting means | 3,400 |
| Resting standard deviations | 3,400 |
| Total reference statistics | 6,800 |
| Nonconstant reference combinations | 3,400 |
| Constant reference combinations | 0 |
| Minimum resting SD | 0.851940484008 |
| Maximum resting SD | 1.12646710444 |
| Zero-SD fallbacks required | 0 |

All resting standard deviations are positive in the
synthetic validation dataset.

The minimum resting SD occurs among participant 05's
features.

The maximum resting SD occurs among participant 06's
features.

The observed reference variability reflects the
synthetic feature-generation process.

It must not be interpreted as measured physiological
variability.

### Independent mathematical verification

The production implementation uses Pandas group-based
mean and standard deviation calculations.

The validation independently estimates reference
statistics using NumPy:

```python
expected_means = np.mean(
    rest_values,
    axis=0,
)

expected_sd = np.std(
    rest_values,
    axis=0,
    ddof=0,
)
```

Every calculated resting reference is compared against
the corresponding independent NumPy result.

The complete normalisation transformation is also
independently reproduced for every participant and
every selected numerical feature.

The observed maximum absolute errors are:

| Comparison | Maximum absolute error |
|---|---:|
| Resting mean calculation | 5.551115123126e-17 |
| Resting SD calculation | 1.110223024625e-15 |
| Normalisation transformation | 3.552713678801e-15 |

All errors are substantially below the absolute
validation tolerance of 1e-10.

The largest transformation error is approximately
28,147 times smaller than that absolute tolerance.

The remaining discrepancies are consistent with
floating-point rounding.

These results demonstrate numerical agreement between
the production implementation and the independent
validation calculation.

### Full-table transformation results

The complete synthetic feature table was transformed
using the configuration-controlled D6 function.

| Measurement | Verified result |
|---|---:|
| Input rows | 14,134 |
| Output rows | 14,134 |
| Input columns | 175 |
| Output columns | 175 |
| Numerical values transformed | 2,402,780 |
| NaN values | 0 |
| Infinite values | 0 |
| Minimum normalised value | -5.230941 |
| Maximum normalised value | 5.086768 |
| Metadata preserved | Yes |
| Index preserved | Yes |
| Row order preserved | Yes |
| Column order preserved | Yes |
| Original input preserved | Yes |

No numerical feature values were clipped.

No participants, windows, or selected feature columns
were removed.

The transformation preserves the agreed feature-table
structure for downstream integration.

### Post-normalisation resting statistics

For nonconstant reference combinations, the expected
normalised resting mean is zero and the expected
population standard deviation is one.

The validation recalculates the resting statistics
after normalisation.

| Measurement | Maximum absolute deviation |
|---|---:|
| Normalised resting mean from zero | 6.335170931477e-17 |
| Normalised resting SD from one | 1.332267629550e-15 |

All 3,400 nonconstant subject-feature combinations
satisfy the specified numerical tolerances.

There were no constant resting features in this
full-size synthetic table.

Constant-reference behaviour was instead verified
through dedicated automated unit tests.

The residual deviations from the mathematical targets
are consistent with floating-point rounding.

### Full-size stimulation independence test

The stimulation independence experiment deliberately
modifies every auditory feature value.

All 7,079 auditory windows are multiplied by 1,000.

The resting observations are left unchanged.

The resting reference statistics are recalculated
using the modified table.

| Measurement | Result |
|---|---:|
| Modified auditory windows | 7,079 |
| Auditory feature multiplier | 1,000 |
| Maximum resting mean change | 0.0 |
| Maximum resting SD change | 0.0 |
| Exact reference equality | PASS |

All participant-specific resting reference statistics
remain exactly unchanged.

This verifies that auditory feature values do not
contribute to the default resting reference estimation.

### Full-size participant independence test

The participant independence experiment deliberately
modifies all feature values belonging to participant 20.

Both resting and auditory features for that participant
are multiplied by 1,000.

The resting reference statistics are then recalculated.

| Measurement | Result |
|---|---:|
| Modified participant | 20 |
| Feature multiplier | 1,000 |
| Other participants examined | 19 |
| Maximum unaffected resting mean change | 0.0 |
| Maximum unaffected resting SD change | 0.0 |
| Exact unaffected reference equality | PASS |

Participant 20's reference statistics change as expected.

The resting means and standard deviations of all other
participants remain exactly unchanged.

This verifies that participant-specific reference
statistics are calculated independently.

### Full-size condition-label independence test

The `condition` metadata values are replaced with
an arbitrary common label.

Resting reference statistics are then recalculated.

The reference means and standard deviations remain
exactly unchanged.

The `experiment` and `subject` identifiers remain
unchanged during this experiment.

This confirms that the implementation does not use
the `condition` column to estimate resting statistics.

It does not establish unrestricted independence from
experimental metadata or guarantee that all possible
downstream evaluation protocols are leakage-free.

### Configuration verification

Both configuration modes were validated against the
complete synthetic feature table.

| Configuration | Verified behaviour |
|---|---|
| `rest_normalise: true` | Participant-specific resting normalisation applied |
| `rest_normalise: false` | Independent copy of the original table returned |

The disabled mode preserves all original feature values.

The enabled mode transforms selected feature values
relative to their respective resting references.

Neither mode modifies the original input table.

Both configuration checks passed.

### Participant-level numerical diagnostics

The following table summarises reference availability
and numerical stability for all participants.

| Participant | Rest windows | Auditory windows | Min. resting SD | Max. resting SD | Max. absolute normalised value |
|---|---:|---:|---:|---:|---:|
| 01 | 354 | 354 | 0.902975 | 1.121017 | 4.593905 |
| 02 | 354 | 354 | 0.899653 | 1.111533 | 5.086768 |
| 03 | 354 | 353 | 0.899870 | 1.079089 | 4.580243 |
| 04 | 354 | 354 | 0.905082 | 1.080377 | 4.636750 |
| 05 | 354 | 354 | 0.851940 | 1.083251 | 4.456776 |
| 06 | 354 | 354 | 0.899750 | 1.126467 | 4.814104 |
| 07 | 354 | 354 | 0.890716 | 1.092801 | 4.712873 |
| 08 | 354 | 354 | 0.925496 | 1.084759 | 4.576914 |
| 09 | 354 | 354 | 0.912567 | 1.092619 | 4.434023 |
| 10 | 354 | 354 | 0.896639 | 1.098765 | 4.494435 |
| 11 | 354 | 354 | 0.891332 | 1.104617 | 4.837286 |
| 12 | 354 | 354 | 0.913997 | 1.082388 | 4.187859 |
| 13 | 354 | 354 | 0.917183 | 1.090437 | 4.736439 |
| 14 | 354 | 354 | 0.873049 | 1.096190 | 5.018862 |
| 15 | 354 | 354 | 0.913313 | 1.115538 | 4.490883 |
| 16 | 354 | 354 | 0.911485 | 1.094044 | 4.728131 |
| 17 | 354 | 354 | 0.893324 | 1.088980 | 4.492871 |
| 18 | 354 | 354 | 0.903272 | 1.108908 | 4.590814 |
| 19 | 352 | 354 | 0.912765 | 1.100226 | 5.230941 |
| 20 | 331 | 354 | 0.895360 | 1.118288 | 4.557177 |

Participant 19 has the largest absolute normalised
feature value.

Participant 12 has the smallest participant-level
maximum absolute normalised feature value.

These observations describe synthetic features only.

A large absolute normalised value is not automatically
a numerical error, an EEG artifact, or a reason to
remove an observation.

No clipping, feature exclusion, or participant exclusion
has been introduced based on these diagnostics.

### Execution performance

The following execution times were observed during
the local full-size synthetic validation.

| Operation | Observed time |
|---|---:|
| Resting reference calculation | 0.0208 s |
| Full-table normalisation | 0.0367 s |
| Complete validation procedure | 0.4897 s |
| D6 automated unit tests | 0.50 s |
| Complete project regression suite | 4.86 s |

The measurements were obtained in the local development
environment using Python 3.15.3.

They are descriptive execution measurements rather than
formal repeated performance benchmarks.

Actual execution times depend on the machine,
software versions, available memory, and input table.

### Generated diagnostic tables

The full-size validation generates three CSV files
under:

```text
results/diagnostics/
```

| File | Rows | Purpose |
|---|---:|---|
| `normalization_reference_statistics.csv` | 3,400 | Participant-feature reference statistics |
| `normalization_subject_summary.csv` | 20 | Participant-level diagnostic summary |
| `normalization_validation_summary.csv` | 1 | Overall validation results |

The original synthetic feature table is not overwritten.

A separate full-size normalised Parquet file is not
required for the diagnostic validation.

This avoids unnecessary duplication of synthetic
feature data.

### Reference statistics CSV schema

The reference statistics table contains one row for
each participant-feature combination.

| Column | Description |
|---|---|
| `subject` | Participant identifier |
| `feature` | Feature name |
| `feature_family` | Feature family |
| `rest_windows` | Number of resting windows |
| `auditory_windows` | Number of auditory windows |
| `rest_mean_before` | Original resting mean |
| `rest_sd_before` | Original resting population SD |
| `rest_mean_after` | Normalised resting mean |
| `rest_sd_after` | Normalised resting population SD |
| `zero_sd_fallback` | Whether the zero-SD safeguard was required |
| `absolute_mean_error` | Absolute deviation from the expected zero mean |
| `absolute_sd_error` | Absolute deviation from the expected resting SD |

The expected normalised resting SD is one for
nonconstant features and zero for constant features.

The table contains 3,400 rows and 12 columns.

### Participant summary CSV schema

The participant summary contains one row per participant.

| Column | Description |
|---|---|
| `subject` | Participant identifier |
| `total_windows` | Total participant windows |
| `rest_windows` | Available resting windows |
| `auditory_windows` | Available auditory windows |
| `features` | Number of selected numerical features |
| `zero_sd_fallbacks` | Number of constant resting feature references |
| `minimum_rest_sd` | Smallest original resting SD |
| `maximum_rest_sd` | Largest original resting SD |
| `maximum_absolute_rest_mean` | Largest absolute normalised resting mean |
| `maximum_rest_sd_error` | Largest normalised resting SD error |
| `maximum_absolute_normalised_value` | Largest absolute transformed feature value |

The table contains 20 rows and 11 columns.

### Overall validation summary CSV

The overall validation summary records:

- Synthetic data identification.
- Dataset dimensions and participant coverage.
- Resting and auditory window counts.
- Number of transformed numerical values.
- Number of subject-feature references.
- Zero-SD fallback count.
- Minimum and maximum reference SDs.
- Independent NumPy comparison errors.
- Post-normalisation resting statistic errors.
- Stimulation and participant independence results.
- Condition-label independence result.
- Metadata and input preservation results.
- Configuration-switch verification.
- NaN and infinite value counts.
- Minimum and maximum normalised values.
- Observed execution times.
- Numerical validation tolerances.
- Overall validation status.

Scientific notation should be used when presenting
very small floating-point errors.

Ordinary DataFrame display formatting may show these
values as 0.0 even though the underlying errors are
small nonzero numbers.

The exact zero changes observed during the independence
experiments are distinct from these rounding errors.

### Scientific visualisations

The D6 visualisation script generates reproducible
figures using the diagnostic CSV files.

Execute:

```bash
python -m scripts.visualize_normalization
```

The figures are saved under:

```text
results/figures/normalization/
```

All five figures include a disclaimer identifying
the feature values as synthetic.

The figures demonstrate software validation and
must not be interpreted as physiological EEG results.

#### Figure 01 — Reference window availability

```text
01_reference_window_counts.png
```

This figure compares the number of resting and auditory
windows available for each participant.

It demonstrates that all 20 participants have an
available resting reference.

Participants 19 and 20 have fewer resting windows
because of the shorter recordings documented during D4.

Participant 03 has one fewer auditory window.

No participants are excluded.

The figure describes reference availability rather
than statistical independence or reference adequacy
for physiological inference.

#### Figure 02 — Resting statistics before and after normalisation

```text
02_reference_statistics_before_after.png
```

This figure contains four panels:

1. Resting means before normalisation.
2. Resting means after normalisation.
3. Resting standard deviations before normalisation.
4. Resting SD deviations after normalisation.

The original resting means vary around zero.

After normalisation, the remaining mean deviations
are approximately on the 1e-17 scale.

The original resting SDs vary around one.

After normalisation, the remaining SD deviations
are approximately on the 1e-15 scale.

The horizontal axes of the before-and-after panels
use different numerical scales.

These scales must be considered when interpreting
the apparent distribution widths.

The discrete values in the post-normalisation
SD-error histogram are consistent with floating-point
rounding near one.

This figure demonstrates the intended mathematical
centering and standardisation behaviour.

It does not demonstrate that the original physiological
feature distributions become Gaussian.

#### Figure 03 — Independent mathematical verification

```text
03_numerical_accuracy.png
```

This figure presents the maximum absolute errors
from the independent NumPy comparisons and
post-normalisation reference checks.

A logarithmic horizontal axis is used because
the observed errors span several numerical scales.

The absolute validation tolerance of 1e-10 is
displayed as a reference line.

All observed errors are substantially below that
reference line.

The largest observed error is approximately
3.5527e-15.

This figure provides evidence of numerical agreement
between the production implementation and the
independent reference calculation.

#### Figure 04 — Resting reference independence

```text
04_reference_independence.png
```

This figure visualises the two mandatory D6
independence experiments.

The first panel shows the reference changes after
all auditory features are multiplied by 1,000.

The second panel shows the reference changes in
participants 01–19 after all participant 20
features are multiplied by 1,000.

Both experiments produce exactly zero changes
in the relevant resting means and standard deviations.

This figure directly supports the official D6
independence acceptance criteria.

It does not establish that every downstream
evaluation protocol is free from leakage.

#### Figure 05 — Participant-level diagnostics

```text
05_subject_diagnostics.png
```

This figure contains three panels:

1. Minimum and maximum resting SDs across the
   170 features for each participant.

2. Maximum absolute normalised feature value
   for each participant.

3. Maximum absolute normalised resting mean and
   resting SD errors for each participant.

No zero-SD reference combinations are present
in the full-size synthetic table.

Participant 19 has the largest absolute
normalised feature value.

All participants satisfy the expected numerical
resting reference properties.

The observed feature magnitudes must not be
interpreted as physiological abnormalities.

### Scientific figure review

All five generated figures were visually reviewed
against the terminal validation results.

The review examined:

- Numerical consistency.
- Appropriate axis scales.
- Correct scientific notation.
- Participant coverage.
- Reference-statistic interpretation.
- Independence-test interpretation.
- Titles, legends, and axis labels.
- Synthetic-data disclaimers.

No scientific or mathematical discrepancies
were identified.

Minor cosmetic issues include slight overlap
between some legends and plotted data, and
one numerical annotation near a plotting boundary.

These issues do not prevent interpretation.

The figures were retained without introducing
unnecessary changes to the visualisation implementation.

For concise reporting, the recommended figures are:

| Figure | Recommended placement |
|---|---|
| Reference window availability | Appendix |
| Before-and-after statistics | Main methodology section |
| Independent mathematical verification | Technical validation section |
| Reference independence | Main methodology or validation section |
| Participant-level diagnostics | Appendix |

Figures 02 and 04 are particularly relevant to
the methodological explanation and official
D6 acceptance requirements.

### Generated output inventory

The complete D6 diagnostic output structure is:

```text
results/
├── diagnostics/
│   ├── normalization_reference_statistics.csv
│   ├── normalization_subject_summary.csv
│   └── normalization_validation_summary.csv
└── figures/
    └── normalization/
        ├── 01_reference_window_counts.png
        ├── 02_reference_statistics_before_after.png
        ├── 03_numerical_accuracy.png
        ├── 04_reference_independence.png
        └── 05_subject_diagnostics.png
```

The output inventory consists of three diagnostic
CSV files and five PNG figures.

These outputs are reproducible through the
committed source scripts.

Generated diagnostic data and normalisation
figures are excluded from Git.

The D6-specific figure exclusion rule is:

```gitignore
# D6 generated normalisation figures
/results/figures/normalization/
```

The source code, tests, configuration, and
documentation are maintained in the repository.

### Complete D6 execution sequence

From the repository root, with the project
environment activated:

```bash
python -m py_compile \
    src/preprocess/normalization.py \
    tests/test_normalization.py \
    scripts/validate_normalization.py \
    scripts/visualize_normalization.py
```

Run the D6 unit tests:

```bash
python -m pytest tests/test_normalization.py -v
```

Run the complete project regression suite:

```bash
python -m pytest -v
```

Ensure the synthetic integration feature table
generated by the walkthrough notebook is available.

Execute the full-size validation:

```bash
python -m scripts.validate_normalization
```

Generate the diagnostic figures:

```bash
python -m scripts.visualize_normalization
```

Inspect the generated diagnostic tables:

```bash
ls -lh results/diagnostics/normalization*
```

Inspect the generated figures:

```bash
ls -lh results/figures/normalization/
```

The visualisation script requires the diagnostic
CSV files generated by the validation script.

Syntax compilation alone does not execute the
validation or generate diagnostic outputs.

### Inspecting the validation summary

The overall validation summary can be examined
using Pandas.

```python
import pandas as pd

summary = pd.read_csv(
    "results/diagnostics/"
    "normalization_validation_summary.csv"
)

with pd.option_context(
    "display.float_format",
    lambda value: f"{value:.12g}",
):
    print(summary.T.to_string(header=False))
```

Scientific notation preserves the interpretation
of the small numerical errors and validation tolerances.

### Scientific limitations

The following limitations must be considered when
interpreting the D6 results.

1. The full-size feature-table validation uses
   synthetic numerical features rather than
   extracted physiological EEG features.

2. The recording metadata reflects the actual
   recording inventory and windowing structure,
   but this does not make the feature values
   physiological measurements.

3. Successful resting mean centering and
   standardisation do not establish improved
   classification accuracy.

4. Resting windows overlap and are not independent
   physiological observations.

5. Resting reference statistics pool available
   EX01 and EX02 windows with equal window weighting.

6. Different recording durations can produce
   different contributions to the pooled reference.

7. The resting EEG may contain artifacts or
   transient disturbances that influence the
   reference mean and standard deviation.

8. Resting-state normalisation does not automatically
   remove artifacts or guarantee robust feature
   distributions.

9. Exactly zero resting SDs are handled using
   a denominator of 1.0.

   This produces centred values rather than genuine
   unit-variance z-scores.

10. Very small nonzero resting SDs may amplify
    deviations from the reference.

    This behaviour requires assessment using
    actual extracted EEG features.

11. D6 normalisation changes the interpretation
    of features from absolute measurements to
    deviations relative to resting references.

    For example, normalised relative-power or
    connectivity features are not required to
    remain within their original numerical bounds.

12. Participant-specific calibration for held-out
    participants assumes their resting recordings
    are available independently of the auditory
    evaluation observations.

13. A fully uncalibrated held-out participant
    cannot be normalised using the current
    participant-specific method.

14. The resting-state control and drift experiments
    require separate calibration considerations.

15. Condition-label independence and participant
    independence do not independently establish
    the absence of all downstream evaluation leakage.

16. No additional continuous-signal baseline
    removal was introduced during D6.

17. No stimulus-locked ERP analysis or ERP
    component extraction was performed.

18. Validation using actual extracted EEG features
    remains pending the BME feature implementation.

19. Automatic production pipeline integration
    remains pending D8.

20. Observed execution times are descriptive
    measurements from the local development
    environment rather than formal benchmarks.

### Implications for feature extraction and classification

The D6 module supports the agreed feature-table
structure without requiring modifications to the
feature extraction algorithms.

The BME feature implementation should provide
the complete feature table, including resting
and auditory observations.

All selected numerical features must contain
finite values.

Reference statistics should be investigated
again using the actual extracted EEG features.

Particular attention should be given to:

- Constant resting features.
- Very small resting standard deviations.
- Large normalised feature magnitudes.
- Residual signal artifacts.
- Differences between resting and auditory
  feature distributions.
- Correct resting experiment identifiers.

The CS-2 evaluation implementation should retain
training-fold-only scaling and feature selection.

D6 does not replace these machine-learning
safeguards.

The MAT experimental evaluation should use
the configuration switch to compare normalised
and non-normalised feature representations.

The resting calibration assumptions must remain
consistent across comparable auditory classification
experiments.

Synthetic validation results should not be used
as evidence of physiological effects or classifier
performance improvements.

### Baseline implementation decision

The D6 implementation retains the existing
signal-processing configuration.

| Component | Decision |
|---|---|
| D2 dataset loading | Unchanged |
| D3 continuous EEG preprocessing | Unchanged |
| D4 windowing | Unchanged |
| D5 signal quality assessment | Unchanged |
| D6 resting reference | EX01 and EX02 |
| Reference weighting | Equal weight per resting window |
| Reference SD | Population SD, ddof=0 |
| Normalisation default | Enabled |
| Zero-SD handling | Denominator fallback of 1.0 |
| Feature clipping | Not introduced |
| Automatic feature exclusion | Not introduced |
| Automatic participant exclusion | Not introduced |
| Classifier-level scaling | Retained |
| Additional signal baseline removal | Deferred pending clarification |
| ERP analysis | Not performed |
| Optional EMD | Separate D7 implementation |
| Production pipeline integration | Pending D8 |

No existing D2–D5 processing functions or
E1–E3 evaluation functions were modified
during D6.

### Final D6 validation summary

| Deliverable | Verified result |
|---|---:|
| Participants validated | 20/20 |
| Total synthetic windows | 14,134 |
| Resting windows | 7,055 |
| Auditory windows | 7,079 |
| Numerical features | 170 |
| Subject-feature combinations | 3,400 |
| Resting means calculated | 3,400 |
| Resting SDs calculated | 3,400 |
| Numerical feature values transformed | 2,402,780 |
| Constant resting references | 0 |
| Zero-SD fallbacks required | 0 |
| NaN outputs | 0 |
| Infinite outputs | 0 |
| Maximum independent transformation error | 3.552713678801e-15 |
| Maximum normalised resting mean error | 6.335170931477e-17 |
| Maximum normalised resting SD error | 1.332267629550e-15 |
| Stimulation-induced reference changes | Exactly 0 |
| Other-participant reference changes | Exactly 0 |
| Condition-label independence | PASS |
| Enabled configuration mode | PASS |
| Disabled configuration mode | PASS |
| Metadata preservation | PASS |
| Original input preservation | PASS |
| D6 unit tests passed | 61/61 |
| Dedicated acceptance tests passed | 4/4 |
| Complete project regression tests passed | 189/189 |
| Known cross-validation warnings | 2 |
| Full-size validation | PASS |
| Diagnostic CSV files generated | 3 |
| Scientific figures generated | 5 |
| Scientific figures reviewed | 5/5 |
| Participants excluded | 0 |
| Features excluded | 0 |

Both official D6 independence acceptance requirements
have been satisfied.

Changing auditory stimulation feature values leaves
the resting reference statistics unchanged.

Changing one participant's feature values leaves
other participants' resting reference statistics
unchanged.

The implementation is configurable and supports
enabled and disabled normalisation experiments.

The agreed B3 feature-table structure is preserved.

The D6 implementation and full-size synthetic
software validation are complete.

Validation using actual physiological EEG features
and automatic production pipeline integration
remain subsequent project activities.
