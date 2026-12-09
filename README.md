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
|---|---:|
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
