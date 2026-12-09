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
| Recording truncation | Deferred to D4 |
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

Recording truncation and windowing are deferred to D4.
Systematic signal quality assessment is deferred to D5.
Resting-state feature normalization is deferred to D6.
Optional EMD preprocessing is deferred to D7.
