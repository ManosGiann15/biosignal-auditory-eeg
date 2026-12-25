# Interfaces — kickoff call sheet

**Status: APPROVED.** This is task S0.

An "interface" is just the agreement on **what you hand to the next person, and in what shape**. Once we agree,
everyone can work at the same time using fake data.

- **Part A (this call, about 30 minutes):** fill it in together. It is the only part you must write in.
- **Part B (reference):** exact file formats. Open it when you start coding. Nothing to fill in.

Share one screen, one person types.

---

# Part A — The call

## Step 1 · Who is who (2 min)

| Code | ✍️ Name | ✍️ GitHub username | In one line |
|---|---|---|---|
| CS-1 | Giannis | gianniskontaxis | gets the data, cleans it, makes the project run |
| CS-2 | Manos | ManosGiann15 | trains and tests the models |
| BME | Mhtsos (team lead) | DemyPrapa | turns signal into features |
| MAT | Giorgos | giorgossoul | experiments, statistics, figures |
| NUR | Zoe | _(optional)_ | literature, interpretation, slides |

## Step 2 · See how the work connects (5 min)

```
 raw files ─> CS-1 ─> clean signal ─> BME ─> feature table ─> CS-2 ─> scores ─> MAT ─> statistics, figures
                                                                                  │
                                                      NUR <── what it all means ──┘
```

Each person reads their row aloud and says "OK" or "I need something else".

| | You get | You give | Start right after the call | ✍️ OK? |
|---|---|---|---|---|
| CS-1 | raw files from PhysioNet | clean signal in windows; fake data for everyone | **D1 first** (others wait for it), then D2–D4 | [x] |
| CS-2 | feature table | predictions and scores | E2, then E1 once D1 is done | [x] |
| BME | clean signal in windows | feature table; which features differ | F1, then F2 once D1 is done | [x] |
| MAT | feature table, scores | statistics, importance ranking, figure style | M1, M2 | [x] |
| NUR | results from BME and MAT | introduction, interpretation, deck | N1, N6 | [x] |

Task codes are explained in `TASKS.md`.

## Step 3 · Make the decisions (20 min)

For each one, the leader reads it out. Tick **Keep** unless someone has a reason to change it.

**Decide 1–3 before anyone sees a real result.** Choosing after seeing scores would make our results look better
than they are.

### 1. Which classifier is our main one? — CS-2 leads
We run four.
- [ ] Keep: **logistic regression**
- [x] ✍️ Change to: **no main classifier.** All four are implemented, evaluated and reported, in search of the best
      one. The side experiments also use all four. If we call one the best, we say it was chosen after seeing the
      scores, so its number is probably optimistic. p-values are corrected for testing four models (method set in M2).

**Update 2026-12-14:** KNN is added as a fifth classifier, suggested by the supervising professor. Where
decisions 1 and 3 say four, read five.

### 2. Which features do we treat as the main result? — BME leads
- [x] Keep: **all features, each compared with the same person's resting EEG**
- [ ] ✍️ Change to: ________

### 3. How do we answer "in-ear or bone: which separates music types better?" — MAT leads
For each person we compare their accuracy in-ear with their accuracy by bone conduction.
- [x] Keep: **accuracy over 4-second windows** (per recording, a person can only score 0, 1/3, 2/3 or 1, which is
      too coarse to compare; we still report it)
- [ ] ✍️ Change to: ________

One paired test per classifier, corrected for four tests (method set in M2).

### 4. A few recordings are longer than 2 minutes. Cut them? — CS-1 leads
- [x] Keep: **yes, cut everything to 120 s**
- [ ] ✍️ Change to: ________

### 5. Which frequencies do we use? — BME leads
- [x] Keep: **filter 1–45 Hz; delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45**
- [ ] ✍️ Change to: ________

### 6. Which band ratios? — BME leads
- [x] Keep: **theta/beta, theta/alpha, alpha/beta** (170 features in total)
- [ ] ✍️ Change to: ________

These are commonly used ratios. We found no paper showing they are optimal, so we do not claim it.
References (from PubMed; **open and check each one before citing it**):
- theta/beta and attentional control: Putman et al. 2014, https://doi.org/10.3758/s13415-013-0238-7
- theta and upper alpha with sleep pressure (the two bands, not the ratio): Klimesch 1999,
  https://doi.org/10.1016/s0165-0173(98)00056-3
- alpha/beta and relaxation during sounds: Li et al. 2022, https://doi.org/10.1121/10.0012222
- limitation, band ratios are non-specific: Donoghue et al. 2020, https://doi.org/10.1523/ENEURO.0192-20.2020

### 7. File type for the feature table? — CS-1 leads
- [x] Keep: **parquet** (small and fast; `pyarrow` must be added to `requirements.txt`)
- [ ] Use CSV instead (opens in Excel, nothing extra to install)

### 8. A recording's windows vote and two classes tie. Who wins? — CS-2 leads
- [x] Keep: **the one the model was more confident about**
- [ ] ✍️ Change to: ________

### 9. Subject S19 is listed as Italian but noted "Fluent in Italian". What do we do? — NUR leads
- [x] Keep: **leave the data as it is and mention the inconsistency in limitations**
- [ ] ✍️ Change to: ________

### 10. Who gets the report template? — NUR leads
✍️ Name: **Mhtsos** (talks with the lab) → put it in `docs/`

## Step 4 · Before you hang up (3 min)

- [x] CS-1 and CS-2 skimmed Part B and accept the file names and columns
- [x] Names copied into `TASKS.md`
- [x] If parquet: `pyarrow` added to `requirements.txt`
- [x] If anything changed in decisions 4–8: the matching lines in Part B were edited
- [x] Everyone agrees → change the status at the top to **APPROVED**

| CS-1 | CS-2 | BME | MAT | NUR |
|---|---|---|---|---|
| [x] | [x] | [x] | [x] | [x] |

---

# The experiments

"Experiment" can mean two things, so we use two words:
- **Recording:** something a participant did in the lab (ex01–ex10). The dataset fixes these.
- **Run:** one analysis we do on those recordings. We choose these.

In tables and code, the column `experiment` always means the recording number.

## Recordings (already done by the dataset authors)

| Number | What the person did | Recordings per person |
|---|---|---|
| ex01 | rested, eyes open | 3 (sessions 1–3) |
| ex02 | rested, eyes closed | 3 (sessions 1–3) |
| ex05 | **in-ear:** song in their own language | 1 |
| ex06 | **in-ear:** song in a foreign language | 1 |
| ex07 | **in-ear:** neutral music | 1 |
| ex08 | **bone conduction:** song in their own language | 1 |
| ex09 | **bone conduction:** song in a foreign language | 1 |
| ex10 | **bone conduction:** neutral music | 1 |

12 recordings × 20 people = 240, about 2 minutes each. ex03 and ex04 are not in the files. Everyone did ex05 to
ex10 in this same order.

## Problems (what the computer has to guess)

We give the computer a piece of brain signal and it guesses what the person was doing. Each kind of guess is a
**problem**.

| Problem | The question | Recordings used | Possible answers | Pure luck | Asked by |
|---|---|---|---|---|---|
| `a` | Was the sound heard through in-ear earphones or bone conduction? | ex05–ex10 | in-ear, bone | 50% | assignment |
| `b` | With **in-ear** earphones, what kind of music was it? | ex05, ex06, ex07 | own language, foreign language, neutral | 33% | assignment |
| `c` | With **bone conduction**, what kind of music was it? | ex08, ex09, ex10 | own language, foreign language, neutral | 33% | assignment |
| `control` | Were the eyes open or closed? | ex01, ex02 | open, closed | 50% | our check that the code works |
| `drift` | Was this the first or the third rest session? | ex01, sessions 1 and 3 | first, third | 50% | our check on time passing |

## Runs (what we do)

**Main settings:** all features, all five classifiers, compared with the person's rest, 4 s windows with 50% overlap,
EMD off. (If decision 2 changes, these change too.)

| # | Run | Question it answers | Problems | Settings | How many | Task |
|---|---|---|---|---|---|---|
| 1 | Code check | Does our code work? | `control` | band power, logistic regression, no rest comparison | 1 | E4 |
| 2 | Baseline | What does a simple model get? | `a` | same as run 1 | 1 | E4 |
| 3 | Model comparison (**main results**) | How well can each classifier do? | `a`, `b`, `c` | all features; 5 classifiers, each with and without rest comparison | 30 | E5 |
| 4 | Window size | Does window length or overlap matter? | `a`, `b`, `c` | main settings with 2, 4, 8 s and 0%, 50% (4 s / 50% is already in run 3) | 75 | M5 |
| 5 | EMD | Does EMD cleaning help? | `a`, `b`, `c` | main settings, EMD on | 15 | M6 |
| 6 | Time-order check | Can time passing alone be detected? | `drift` | main settings | 5 | M8 |
| | | | | **Total** | **127** | |

Then we study the results:

| Step | Uses | Task |
|---|---|---|
| Luck (shuffle) test | the 15 main-settings results for `a`, `b`, `c` and the 5 of run 6, 500 shuffles each | E7, M8 |
| In-ear vs bone: which separates music types better? | main-settings runs for `b` and `c`, per classifier | M9 |
| Which features does the model rely on? | main-settings runs for `a`, `b`, `c`, per classifier | M7 |
| Does the rest comparison help? | pairs inside run 3 | M6 |
| Which features differ between conditions? (no classifier) | feature table | F9 |

---

# Part B — Reference (nothing to fill in)

The formats below follow the suggestions in Part A. Example numbers are **made up**.
After approval, tell the team before changing anything, and add a line to the change log at the end.

| If you are | Read |
|---|---|
| CS-1 | B1, B2, B3, B7 |
| CS-2 | B1, B3, B4, B5, B6 |
| BME | B1, B2, B3, B5 |
| MAT | B1, B5, B6 |
| NUR | B1 (the codes you will see in tables) |

## B1 · Names and codes everyone uses

| Item | Value |
|---|---|
| Channels, always in this order | `T7, F8, Cz, P4` |
| Channel pairs | `T7-F8, T7-Cz, T7-P4, F8-Cz, F8-P4, Cz-P4` |
| Sampling rate / unit | 200 Hz / microvolts |
| Subject | number 1–20 |
| Session | 1–3 for rest, 0 for music recordings |
| Window | number, starts at 0 in every recording |

| `experiment` | `condition` | conduction |
|---|---|---|
| 1 | `rest_open` | — |
| 2 | `rest_closed` | — |
| 5, 6, 7 | `native`, `non_native`, `neutral` | in-ear |
| 8, 9, 10 | `native`, `non_native`, `neutral` | bone |

`condition` does not say in-ear or bone: get that from `experiment`.

| `problem` | Data used | Class 0 | Class 1 | Class 2 | Guessing scores |
|---|---|---|---|---|---|
| `a` | ex05–10 | in-ear | **bone** (positive class) | — | 50% |
| `b` | ex05–07 | native | non-native | neutral | 33% |
| `c` | ex08–10 | native | non-native | neutral | 33% |
| `control` (check that code works) | ex01, ex02 | eyes open | **eyes closed** | — | 50% |
| `drift` (time-order check) | ex01, sessions 1 and 3 | session 1 | **session 3** | — | 50% |

## B2 · Loading and cleaning — written by CS-1

```python
list_recordings(raw_dir)  -> table with columns: subject, experiment, session, path
load_signal(path)         -> array (4, n_samples), raw, rows in channel order
preprocess(signal, fs, config)  -> (array (4, n_samples), new_fs)
sliding_windows(signal, fs, length_s, overlap)  -> array (n_windows, 4, samples_per_window)
```

Example: 120 s at 200 Hz, 4 s windows, 50% overlap → shape `(59, 4, 800)`.


For the complete duration-cap and windowing stage, use:

```python
from src.preprocess.windowing import window_recording

windows = window_recording(cleaned, fs, config)
```

This helper applies the configured duration cap before
generating overlapping windows.

Calling `sliding_windows()` directly does not apply the
duration cap.

See the D4 windowing implementation details below.


## B3 · Feature table — written by BME

File: `data/processed/features_<settings>.parquet`, e.g. `features_w4_o50_emdoff.parquet`. One row per window.

```python
build_features(config)  -> table
rest_normalise(table, feature_columns, rest_experiments=[1, 2])  -> same shape   # written by CS-1
```

The D6 resting-state normalisation implementation is available in
`src/preprocess/normalization.py`.

The existing `rest_normalise()` interface remains compatible with
the agreed B3 contract.

The implementation also provides `compute_rest_statistics()` for
reference inspection and `normalise_features()` as the
configuration-controlled entry point.

The input feature table must include the configured resting
reference recordings when normalisation is enabled.

See the D6 implementation details below.


| subject | experiment | condition | session | window | abspower__T7__alpha | wpli__T7-F8__beta |
|---|---|---|---|---|---|---|
| 1 | 5 | native | 0 | 0 | 0.82 | 0.31 |
| 1 | 5 | native | 0 | 1 | 0.77 | 0.18 |

The first five columns identify the row. Every other column is one feature, named
`family__location__detail` (**two** underscores). No missing or infinite values.

| family | location | detail | Columns |
|---|---|---|---|
| `abspower` (log10) | channel | band | 20 |
| `relpower` (0–1) | channel | band | 20 |
| `ratio` | channel | `theta_beta`, `theta_alpha`, `alpha_beta` | 12 |
| `entropy` | channel | `spectral` | 4 |
| `hjorth` | channel | `activity`, `mobility`, `complexity` | 12 |
| `stats` | channel | `std`, `skew`, `kurtosis` | 12 |
| `coh` | pair | band | 30 |
| `plv` | pair | band | 30 |
| `wpli` | pair | band | 30 |
| | | **Total** | **170** |

Feature sets: `bandpower` = `abspower` + `relpower` (40 columns); `all` = every family (170).

## B4 · Models — written by CS-2

```python
build(model_name, config)  -> (sklearn Pipeline, param_grid)
```

- `model_name`: `logreg`, `lda`, `svm`, `rf`, `knn`
- Pipeline steps are always called `scale`, `select`, `clf` (so grid keys look like `select__k`, `clf__C`)

## B5 · Result files

Run name: `<problem>__<features>__<model>__<norm>[__<tag>]`, e.g. `a__bandpower__logreg__rest`.
`norm` is `none` or `rest`; `tag` marks ablations, e.g. `w2_o0` or `emdon`.

**Predictions** (CS-2) — `results/predictions/<run>.csv`. `subject` is the person left out of training.
Three classes add `score_2`.

| subject | experiment | session | window | y_true | y_pred | score_0 | score_1 |
|---|---|---|---|---|---|---|---|
| 1 | 5 | 0 | 0 | 0 | 1 | 0.42 | 0.58 |

**Scores per person** (CS-2) — `results/<run>.csv`. `level` is `window` or `recording` (majority vote).

| level | subject | accuracy | sensitivity | specificity | f1 |
|---|---|---|---|---|---|
| window | 1 | 0.55 | 0.60 | 0.50 | 0.57 |
| recording | 1 | 0.67 | 0.67 | 0.67 | 0.67 |

**Summary** (CS-2) — `results/summary.csv`, one row per run and level, with columns:
`run, problem, features, model, norm, tag, level, chance, n_permutations, p_value`, and `_mean` and `_sd`
for each of `accuracy, sensitivity, specificity, f1`.

**Feature importance** (MAT) — `results/importance/<run>.csv`. Importance = how much the left-out person's
window accuracy drops when that feature is shuffled.

| subject | feature | importance |
|---|---|---|
| 1 | relpower__Cz__alpha | 0.012 |

**Per-feature statistics** (BME) — `results/feature_stats/<problem>.csv`. `mean_class2` is empty for two classes.

| feature | test | statistic | p | q_fdr | effect_size | mean_class0 | mean_class1 | mean_class2 |
|---|---|---|---|---|---|---|---|---|
| relpower__Cz__alpha | friedman | 3.1 | 0.21 | 0.64 | 0.08 | 0.22 | 0.24 | 0.23 |

## B6 · How scores are calculated

- Two classes: sensitivity = share of class 1 found, specificity = share of class 0 found, F1 of class 1.
- Three classes: each class against the other two, then the average of the three.
- Report mean ± SD across the 20 left-out people (sample SD).

## B7 · Settings file and run command — written by CS-1

`configs/default.yaml` (code reads these; no numbers written inside the code):

```yaml
seed: 42
paths: {raw: data/raw, processed: data/processed, results: results}
preprocess:
  max_duration_s: 120
  target_fs: 200
  notch_hz: 50
  notch_q: 30
  bandpass_hz: [1, 45]
  filter_order: 4
  emd: {enabled: false, drop_imfs: [0]}
window: {length_s: 4.0, overlap: 0.5}
features:
  bands: {delta: [1, 4], theta: [4, 8], alpha: [8, 13], beta: [13, 30], gamma: [30, 45]}
  rest_experiments: [1, 2]
  rest_normalise: true
cv: {inner_splits: 5, n_jobs: -1}
permutation: {n: 500}
```

Run with `python run.py --config configs/default.yaml`. The standard execution generates fixed-baseline results in `results/baseline/`. Figure generation and optimised experiments use separate scripts.


### D3 preprocessing implementation details

- Linear detrending is applied independently to each EEG channel.
- The 50 Hz notch filter uses a quality factor of 30.
- The 1–45 Hz Butterworth bandpass filter uses prototype order 4.
- Both filters use zero-phase forward-backward SOS filtering.
- Resampling is performed only when the original sampling
  frequency differs from the target sampling frequency.
- Recording truncation and windowing are handled in D4.
- Resting-state feature normalization is handled in D6.
- Optional EMD preprocessing is handled in D7.

The interface `preprocess(signal, fs, config)` remains unchanged.

The notch quality factor and Butterworth prototype order
are additional engineering choices introduced during D3,
subject to team review.



### D4 windowing implementation details

The duration cap and sliding-window implementation are located
in `src/preprocess/windowing.py`.

Available functions:

```python
truncate_signal(signal, fs, max_duration_s)
    -> array (4, n_retained_samples)

sliding_windows(signal, fs, length_s, overlap)
    -> array (n_windows, 4, samples_per_window)

window_recording(signal, fs, config)
    -> array (n_windows, 4, samples_per_window)
```

#### Implementation behaviour

- The existing B2 `sliding_windows()` interface is unchanged.
- The channel order remains T7, F8, Cz, P4.
- The duration cap retains the beginning of each recording.
- Shorter recordings are preserved without padding.
- Maximum retained duration is converted to samples using floor.
- Window lengths and strides are rounded to whole samples.
- Overlap is specified as a fraction in the interval [0, 1).
- Only complete windows are returned.
- Windows are indexed sequentially starting from zero.
- The input EEG signal is not modified.
- The duration cap is applied after D3 preprocessing.
- No additional filtering or normalization is performed
  during windowing.
- Valid retained signals shorter than one complete window
  return an empty array with shape
  `(0, 4, samples_per_window)`.
- Input signals must satisfy the existing signal validation
  requirements, including at least two time samples.

#### Configuration integration

The `window_recording()` function reads the following
configuration values:

- `config["preprocess"]["max_duration_s"]`
- `config["window"]["length_s"]`
- `config["window"]["overlap"]`

The sampling frequency is supplied by the preceding
`preprocess()` function.

No changes to the existing B7 configuration schema
are required.

Default configuration:

| Parameter | Value |
|---|---:|
| Sampling frequency | 200 Hz |
| Maximum recording duration | 120 seconds |
| Window duration | 4 seconds |
| Window overlap | 50% |
| Window stride | 400 samples |
| Samples per window | 800 |
| Windows per standard recording | 59 |

A standard 120-second recording produces an output array
with shape `(59, 4, 800)`.

#### Integration with downstream modules

The recommended processing sequence is:

```python
from src.data.loader import load_signal
from src.preprocess.pipeline import preprocess
from src.preprocess.windowing import window_recording

raw = load_signal(recording_path)

cleaned, fs = preprocess(raw, 200, config)

windows = window_recording(cleaned, fs, config)
```

Downstream modules should use `window_recording()` when
both the duration cap and windowing are required.

Calling `sliding_windows()` directly does not apply
the configured duration cap.

Each individual window has shape
`(4, samples_per_window)`.

Feature extraction must preserve the metadata columns
defined in B3, including the subject, experiment,
condition, session and zero-based window identifier.

#### Validation results

- 39/39 D4 unit tests passed.
- 74/74 combined local regression tests passed.
- All 240 real EEG recordings successfully validated.
- 14,134 complete EEG windows generated.
- Three recordings truncated to 120 seconds.
- No recordings excluded.
- Zero NaN values.
- Zero infinite values.

All six combinations of window duration (2, 4 and 8 seconds)
and overlap (0% and 50%) have been verified through
automated unit tests.

#### Scientific considerations

The complete recording is preprocessed before applying
the duration cap. Consequently, forward-backward filtering
allows samples beyond the duration cap to influence
retained filtered samples.

Overlapping windows share EEG samples and are therefore
statistically dependent.

Subject-wise cross-validation must prevent windows from
the same participant from appearing in both training
and testing sets.

Successful numerical validation does not establish
that the EEG windows are artifact-free.

Further implementation details, reproducible commands,
dataset statistics and scientific visualization instructions
are documented in `README.md`.




### D5 implementation — EEG signal quality and Filtered_Data sanity check

#### Purpose

D5 provides an independent diagnostic assessment of EEG
signal quality across the complete dataset.

The implementation evaluates recording lengths, channel
amplitude variability, exploratory statistical outliers,
and spectral agreement with the filtered recordings
provided by the original dataset authors.

D5 does not modify the existing production preprocessing
pipeline, feature extraction interfaces, classification
interfaces, or configuration schema.

No automatic recording, channel, or window exclusion
is introduced.

#### Implementation files

| File | Responsibility |
|---|---|
| `scripts/assess_signal_quality.py` | Dataset-wide channel statistics and exploratory quality flags |
| `scripts/compare_filtered_data.py` | Matched reference spectral comparison |
| `scripts/visualize_signal_quality.py` | Dataset-wide quality visualization |
| `tests/test_signal_quality.py` | Automated D5 unit tests |

The implementation reuses the existing B2 data-loading
and preprocessing functionality.

No additional Python dependencies are required.

#### Input requirements

The dataset-wide assessment operates on the original
segmented EEG recordings.

The preferred input location is:

```text
data/parquet/Segmented_Data/
```

If the Parquet directory is unavailable, the script uses:

```text
data/raw/Segmented_Data/
```

The reference spectral comparison requires both original
CSV directories:

```text
data/raw/Segmented_Data/
data/raw/Filtered_Data/
```

The standard project channel order remains:

```python
CHANNELS = ["T7", "F8", "Cz", "P4"]
```

The dataset sampling frequency is 200 Hz.

The expected input signal dimensions are:

```text
(4, n_samples)
```

The complete recording duration is used for D5.

The D4 duration cap and sliding-window segmentation
are deliberately not applied during this diagnostic
assessment.

#### Channel statistics interface

Location:

```text
scripts/assess_signal_quality.py
```

Function signature:

```python
channel_statistics(signal)
```

Input:

- A numerical EEG array with shape `(4, n_samples)`.
- At least one sample per channel.
- Finite numerical values.
- Channels arranged in the standard project order.

Output:

A pandas DataFrame with four rows, containing one
row per EEG channel.

| Column | Description |
|---|---|
| `channel` | EEG channel identifier |
| `mean` | Mean signal amplitude |
| `std` | Population standard deviation |
| `minimum` | Minimum signal amplitude |
| `maximum` | Maximum signal amplitude |
| `peak_to_peak` | Maximum minus minimum amplitude |
| `flat_channel` | Boolean exact-flatness indicator |

Standard deviation is calculated with `ddof=0`.

A channel is classified as exactly flat when its
peak-to-peak amplitude equals zero.

The function does not modify the input signal.

Invalid signal dimensions, empty signals, NaN values,
and infinite values raise `ValueError`.

#### Exploratory outlier detection interfaces

Function signature:

```python
iqr_bounds(values, multiplier=1.5)
```

Returns:

```text
(lower_bound, upper_bound)
```

The bounds are calculated using:

$$
IQR=Q_3-Q_1
$$

$$
L=Q_1-1.5IQR
$$

$$
U=Q_3+1.5IQR
$$

The multiplier is configurable through the function
argument and defaults to 1.5.

It is not a new B7 configuration parameter.

Function signature:

```python
flag_sd_outliers(table)
```

Required input columns:

```text
channel
raw_std
cleaned_std
```

The function returns a copy of the input DataFrame
with additional exploratory SD boundaries and
Boolean flags.

The boundaries are calculated independently for
each EEG channel and preprocessing stage.

Additional columns:

```text
raw_sd_lower_bound
raw_sd_upper_bound
raw_low_sd
raw_high_sd

cleaned_sd_lower_bound
cleaned_sd_upper_bound
cleaned_low_sd
cleaned_high_sd
```

These flags indicate statistical unusualness.

They are not confirmed artifact labels or automatic
exclusion criteria.

#### Recording and dataset assessment interfaces

Function signatures:

```python
assess_recording(record, config)

assess_dataset(config)

save_results(table, output_dir)
```

`assess_recording()` accepts one recording from the
existing D2 recording inventory and the project
configuration.

It loads the original signal, calculates channel
statistics, applies D3 preprocessing, and calculates
the corresponding cleaned statistics.

`assess_dataset()` processes all 240 segmented EEG
recordings and returns the combined quality table.

The expected output contains:

```text
240 recordings x 4 channels = 960 rows
```

The implementation rejects unexpected recording counts
and duplicate recording-channel combinations.

`save_results()` generates the detailed channel-level,
recording-level, and flagged-channel CSV tables.

#### Quality assessment output files

All diagnostic CSV files are saved under:

```text
results/diagnostics/
```

| File | Verified data rows |
|---|---:|
| `signal_quality_channels.csv` | 960 |
| `signal_quality_recordings.csv` | 240 |
| `signal_quality_outliers.csv` | 114 |

The recording-level table has the following schema:

```text
recording
subject
experiment
session
raw_samples
raw_duration_s
cleaned_samples
cleaned_duration_s
T7_raw_std
F8_raw_std
Cz_raw_std
P4_raw_std
T7_cleaned_std
F8_cleaned_std
Cz_cleaned_std
P4_cleaned_std
```

The verified recording-level table dimensions are:

```text
(240, 16)
```

These diagnostic tables are separate from the B3
classification feature table.

They must not be used directly as classifier inputs.

#### Reference sample-alignment interfaces

Location:

```text
scripts/compare_filtered_data.py
```

Function signatures:

```python
read_sample_indices(path)

verify_sample_alignment(raw_path, filtered_path)
```

`read_sample_indices()` reads the first CSV column
and validates that the sample indices are finite,
integer-valued, and consecutive.

`verify_sample_alignment()` requires exact equality
between the segmented and filtered sample-index arrays.

It returns the number of matched samples.

A mismatch raises `ValueError`.

The implementation does not silently shift, truncate,
or pad mismatched recordings.

#### Power spectral density interface

Function signature:

```python
compute_psd(signal, fs)
```

Inputs:

- EEG signal with shape `(4, n_samples)`.
- Positive sampling frequency.
- Finite numerical signal values.
- Sufficient samples for at least one Welch segment.

Returns:

```python
frequencies, psd
```

Welch PSD estimation uses:

| Parameter | Value |
|---|---|
| Window function | Hann |
| Segment duration | 4 seconds |
| Segment overlap | 50% |
| Segment detrending | Constant |
| Scaling | Density |

At the dataset sampling frequency of 200 Hz:

```text
Samples per Welch segment: 800
Overlapping samples: 400
Frequency-bin spacing: 0.25 Hz
Frequency range: 0-100 Hz
Number of frequency bins: 401
```

The expected output dimensions at 200 Hz are:

```text
frequencies: (401,)
psd:         (4, 401)
```

The same spectral estimation settings are applied
to original, project-preprocessed, and authors'
filtered EEG signals.

#### Spectral band-power interfaces

Function signature:

```python
band_power(frequencies, psd, low, high)
```

The function integrates PSD values within the
specified frequency band using trapezoidal
numerical integration.

The frequency grid must be strictly increasing,
and PSD values must be finite and non-negative.

The selected band must contain at least two
frequency bins.

Function signature:

```python
power_ratio_db(numerator, denominator)
```

The relative power ratio is defined as:

$$
R_{dB}=10\log_{10}
\left(\frac{P_1}{P_2}\right)
$$

Positive values indicate greater numerator power.

Negative values indicate lower numerator power.

Zero indicates equal integrated spectral power.

Ratios involving zero power are returned as NaN.

Negative or non-finite power inputs are rejected.

#### Diagnostic spectral bands

| Band | Frequency range (Hz) |
|---|---|
| `delta` | 1-4 |
| `theta` | 4-8 |
| `alpha` | 8-13 |
| `beta` | 13-30 |
| `gamma` | 30-45 |
| `common_passband` | 1-40 |
| `upper_passband` | 40-45 |
| `mains_region` | 49-51 |

These bands are used for diagnostic comparison.

The additional comparison regions do not modify
the existing B3 feature definitions or B7
configuration schema.

Some diagnostic frequency regions overlap and
must not be treated as mutually exclusive
components of total signal power.

#### Matched recording comparison interface

Function signature:

```python
compare_recording(
    recording,
    config,
    output_dir,
    show=False,
)
```

The function compares:

1. Original segmented EEG.
2. EEG preprocessed using the D3 pipeline.
3. Authors' filtered EEG.

The implementation requires matching sample
indices, compatible signal dimensions, a
200 Hz reference sampling frequency, and
identical PSD frequency grids.

It returns a DataFrame containing quantitative
spectral comparisons and generates a four-channel
PSD comparison figure.

The default selection contains eight recordings:

```text
s01_ex01_s01
s02_ex02_s01
s03_ex05
s04_ex06
s05_ex07
s06_ex08
s07_ex09
s08_ex10
```

This selection covers all eight experiment identifiers
and eight different participants.

#### Reference comparison output schema

The quantitative comparison results are saved to:

```text
results/diagnostics/filtered_data_comparison.csv
```

The output columns are:

```text
recording
channel
samples
duration_s
sampling_frequency
sample_indices_match
band
low_hz
high_hz
raw_power
cleaned_power
authors_power
cleaned_vs_raw_db
authors_vs_raw_db
cleaned_vs_authors_db
```

The verified default output dimensions are:

```text
(256, 15)
```

The 256 rows represent:

```text
8 recordings x 4 channels x 8 frequency bands
```

All eight selected recording pairs passed the
complete sample-index alignment check.

No undefined cleaned/reference power ratios
were observed.

#### Reproducible execution commands

From the repository root, with the virtual
environment active:

```bash
python -m scripts.assess_signal_quality

python -m scripts.compare_filtered_data

python -m scripts.visualize_signal_quality
```

Optional interactive visualization:

```bash
python -m scripts.compare_filtered_data --show

python -m scripts.visualize_signal_quality --show
```

Specific recordings can be compared using:

```bash
python -m scripts.compare_filtered_data \
    --recordings s01_ex01_s01 s02_ex02_s01
```

The default eight-recording execution should be
used to reproduce the official D5 results.

A custom recording selection overwrites the
spectral comparison CSV. Rerun the default
comparison before regenerating the official
dataset-wide summary figures.

#### Generated visualizations

D5 generates eight individual PSD comparison
figures and five dataset-wide summary figures.

Output directory:

```text
results/figures/quality/
```

The five dataset-wide figures are:

```text
recording_duration_distribution.png
channel_sd_distribution.png
cleaned_sd_heatmap.png
sd_outlier_counts.png
filtered_band_power_difference.png
```

All 13 figures were generated successfully
and visually reviewed.

The existing D3 visualization script was also
reused to investigate the following recordings:

```text
s01_ex05
s02_ex07
s17_ex07
```

Generated diagnostic CSV files and figures
are excluded from Git through `.gitignore`.

The source scripts remain version-controlled
for reproducibility.

#### Configuration compatibility

D5 reuses the existing B7 configuration.

Relevant settings include:

```yaml
paths:
  raw: data/raw
  results: results

preprocess:
  target_fs: 200
  notch_hz: 50
  notch_q: 30
  bandpass_hz: [1, 45]
  filter_order: 4
  emd:
    enabled: false
```

No D5-specific configuration keys are introduced.

The D4 duration cap and window parameters remain
unchanged and are not applied by D5.

The diagnostic Welch segment duration and overlap
are defined independently in the comparison script.

They do not automatically change when the
classification window configuration is modified.

#### Validation results

- 38/38 D5 unit tests passed.
- 112/112 combined local regression tests passed,
  excluding the incomplete E2 metrics implementation.
- All 240 recordings successfully assessed.
- All 960 recording-channel combinations analyzed.
- Zero exactly flat original channels.
- Zero exactly flat preprocessed channels.
- 87 original high-SD flags.
- 33 preprocessed high-SD flags.
- Zero low-SD flags at either stage.
- 114 unique flagged recording-channel combinations.
- 51 recordings containing at least one flag.
- Three unusual recordings individually investigated.
- Eight matched Filtered_Data recordings compared.
- 256 quantitative spectral comparison rows generated.
- Zero undefined cleaned/reference spectral ratios.
- Four diagnostic CSV files generated.
- 13 D5 scientific figures generated.
- No recordings automatically excluded.

Local D5 unit-test result:

```text
38 passed in 0.79s
```

Combined regression command:

```bash
python -m pytest -v --ignore=tests/test_metrics.py
```

Verified result:

```text
112 passed, 2 warnings in 4.70s
```

The warnings originate from intentional invalid
cross-validation split tests in E1.

At the time of validation, unrestricted regression
testing was blocked by the missing E2 metrics
implementation.

Full-project testing must be repeated when
that dependency becomes available.

#### Principal scientific findings

The overall mean channel standard deviation
decreased from approximately 19.8400 microvolts
to 5.8445 microvolts after preprocessing.

This represents a reduction of approximately
70.54% in mean amplitude variability.

The number of exploratory high-SD flags
decreased from 87 to 33.

F8 accounts for 15 of the 33 cleaned
high-SD flags.

The individual recording investigations revealed:

- `s01_ex05`: intermittent high-amplitude
  excursions, particularly in F8.

- `s02_ex07`: a prominent synchronized
  multichannel disturbance approximately
  between 53 and 60 seconds.

- `s17_ex07`: low cleaned P4 variability
  without an exactly flat signal.

The precise origin of the suspected disturbances
has not been established.

#### Reference spectral comparison results

Median integrated spectral power differences
relative to the authors' filtered recordings:

| Frequency band | Median difference (dB) |
|---|---:|
| Delta | +1.444 |
| Theta | +0.054 |
| Alpha | +0.153 |
| Beta | +1.371 |
| Gamma | +3.744 |
| Common passband | +0.777 |
| Upper passband | +3.198 |
| Mains region | -3.859 |

Theta and alpha bands demonstrate particularly
close descriptive agreement.

The systematic differences in other bands are
consistent with differences in bandpass cutoffs,
filter orders, and effective filtering responses.

The project retains approximately 2.37 times
the reference gamma-band power at the median.

The project retains approximately 41.1% of the
reference power in the 49-51 Hz region at
the median.

These results describe relative spectral power
and do not establish that one filtering
methodology is scientifically superior.

#### Downstream integration

D5 is an independent diagnostic stage.

No additional mandatory function call is
introduced into the production pipeline.

The existing loading, preprocessing,
windowing, feature extraction, and
classification interfaces remain unchanged.

The BME feature-extraction team should be
aware that residual transient disturbances
may influence amplitude-sensitive, spectral,
and connectivity features.

Per-subject resting-state feature normalization
will be implemented separately during D6.

Optional EMD-based preprocessing will be
investigated separately during D7.

No D5-derived exclusion threshold should be
applied to classification data without
scientific justification, team agreement,
and appropriate leakage controls.

#### Scientific considerations

Standard deviation measures amplitude
variability rather than directly measuring
artifact burden.

A reduction in standard deviation must not
be interpreted as an equivalent percentage
of noise removed.

Exactly flat-channel detection does not
identify all possible signal-quality problems.

Exploratory IQR boundaries are estimated
independently for original and cleaned
signals and therefore do not directly
quantify artifact removal.

The authors' filtered recordings serve as
comparative references rather than
artifact-free ground truth.

The eight-recording comparison is descriptive
and does not establish formal statistical
equivalence.

Measurements from channels belonging to
the same recording or participant are
not statistically independent.

D5 uses complete recording durations and
therefore does not necessarily describe
only the samples retained by D4.

The agreed baseline preprocessing and
windowing configuration remains unchanged.

Further scientific interpretation, mathematical
definitions, dataset statistics, individual
recording investigations, and reproducible
visualization instructions are documented
in `README.md`.





### D6 implementation — Per-subject resting-state feature normalisation

#### Objective

D6 expresses extracted numerical EEG features relative to the
resting reference distribution of the same participant.

The implementation operates on extracted features rather than
continuous EEG voltage samples.

It does not replace D3 preprocessing or classifier-level
training-fold standardisation.

#### Implementation files

| File | Responsibility |
|---|---|
| `src/preprocess/normalization.py` | Core normalisation implementation |
| `tests/test_normalization.py` | Automated unit and acceptance tests |
| `scripts/validate_normalization.py` | Full-size synthetic integration validation |
| `scripts/visualize_normalization.py` | Diagnostic visualisations |
| `configs/default.yaml` | Normalisation configuration |
| `.gitignore` | Generated normalisation figure exclusion |

No additional external dependencies are required.

#### Public interfaces

```python
compute_rest_statistics(
    table,
    feature_columns,
    rest_experiments=None,
)
```

Returns two Pandas DataFrames containing resting means and
population standard deviations.

Both DataFrames are indexed by participant and contain the
selected feature names as columns.

Exactly zero reference standard deviations are retained.

```python
rest_normalise(
    table,
    feature_columns,
    rest_experiments=None,
)
```

Returns a normalised feature table preserving the input shape,
metadata, row order, column order, and index.

```python
normalise_features(
    table,
    feature_columns,
    config,
)
```

Provides the configuration-controlled entry point.

When enabled, participant-specific normalisation is applied.

When disabled, an independent copy of the input is returned.

The original input table is never modified.

The existing B3 interface remains compatible with the
implementation.

Using None as the default reference argument avoids a mutable
default list. The effective default remains EX01 and EX02.

#### Implementation constants

```python
METADATA_COLUMNS = (
    "subject",
    "experiment",
    "condition",
    "session",
    "window",
)

DEFAULT_REST_EXPERIMENTS = (1, 2)
```

#### Input contract

Enabled normalisation requires a nonempty Pandas DataFrame
containing the five required B3 metadata columns.

| Metadata column | Description |
|---|---|
| `subject` | Participant identifier |
| `experiment` | Experimental recording identifier |
| `condition` | Experimental condition |
| `session` | Recording session identifier |
| `window` | Window identifier within a recording |

Selected feature columns must contain finite real numerical
values.

The implementation supports the complete 170-feature
representation or explicitly selected feature subsets.

Every participant must have an available resting reference
when normalisation is enabled.

#### Output contract

The transformation preserves:

- Input table shape.
- Metadata values and types.
- Original row and column ordering.
- Original DataFrame index.
- Unselected feature columns.
- Original input DataFrame.

Selected transformed features use float64 numerical precision.

No participants, windows, or selected feature columns are removed.

No automatic clipping or imputation is performed.

#### Resting reference selection

The default resting experiments are EX01 and EX02.

| Experiment | Default reference membership |
|---|---|
| EX01 — eyes open | Included |
| EX02 — eyes closed | Included |
| EX05–EX10 — auditory recordings | Excluded |

Reference observations are selected using:

```python
rest_mask = table["experiment"].isin(rest_experiments)
```

Reference statistics are estimated independently for each
participant and feature.

All available resting windows are pooled with equal window
weighting.

The implementation does not independently balance contributions
by recording, session, or resting condition.

The condition metadata column is not used to estimate reference
statistics.

Correct experiment identifiers remain necessary.

#### Mathematical definition

For participant s and feature f, let R_s denote the selected
resting windows and N_s denote their number.

The resting feature mean is:

$$
\mu_{s,f}
=
\frac{1}{N_s}
\sum_{i \in R_s} x_{i,f}
$$

The resting population standard deviation is:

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

Population standard deviation is calculated with ddof=0.

For nonconstant resting features, the resulting resting mean
is approximately zero and population standard deviation is
approximately one.

Auditory observations are not constrained to have zero mean
or unit standard deviation.

#### Zero standard deviation handling

Exactly zero resting standard deviations are replaced with
1.0 in the transformation denominator.

```python
safe_standard_deviations = standard_deviations.mask(
    standard_deviations == 0.0,
    1.0,
)
```

The original reference statistics retain their actual zero SD.

This fallback produces mean-centred values rather than genuine
unit-variance z-scores.

The expected normalised resting SD remains zero for constant
reference features.

Very small nonzero SDs are not replaced with arbitrary thresholds.

Their effects must be assessed using actual extracted EEG features.

No automatic clipping is introduced.

#### Missing resting references

Enabled normalisation raises a ValueError if any participant
has no observations belonging to the configured resting experiments.

No reference statistics are substituted from other participants,
auditory observations, or the complete dataset.

Disabled normalisation does not require resting observations.

#### Input validation

| Property | Requirement |
|---|---|
| Input type | Pandas DataFrame |
| Enabled input table | Nonempty |
| Column names | Unique |
| Required metadata | All five columns present |
| Metadata values | No missing values |
| Selected feature columns | Nonempty and unique |
| Selected features | Present in input table |
| Metadata selected as features | Not permitted |
| Feature values | Real numerical values |
| Boolean or complex features | Not permitted |
| NaN or infinite selected values | Not permitted |
| Resting experiment selection | Nonempty and unique |
| Resting experiment identifiers | No missing values |
| Resting reference | Available for every participant |
| Calculated reference statistics | Finite |
| Transformed feature values | Finite |

Invalid inputs raise TypeError or ValueError as appropriate.

The disabled mode bypasses normalisation-specific validation
but still requires a DataFrame and Boolean configuration switch.

The implementation supports shuffled rows, nonconsecutive
indices, and duplicate DataFrame index values.

The full-size validation separately checks for duplicate
experimental metadata combinations.

#### B7 configuration addition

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

| Configuration key | Type | Default |
|---|---|---|
| `features.rest_experiments` | List | `[1, 2]` |
| `features.rest_normalise` | Boolean | `true` |

For non-normalised ablation experiments, set
`features.rest_normalise` to `false`.

Quoted Boolean strings are not accepted.

Existing preprocessing, windowing, cross-validation, model,
and permutation settings remain unchanged.

The configuration key becomes operational when
`normalise_features()` is called.

Automatic production pipeline integration remains pending D8.

#### Configuration-controlled usage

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
```

The input table must include resting observations when
normalisation is enabled.

The function does not overwrite the source Parquet file.

#### Independence safeguards

Stimulation independence:

All 7,079 auditory windows were modified by multiplying their
numerical feature values by 1,000.

All resting reference statistics remained exactly unchanged.

Participant independence:

All numerical feature values belonging to participant 20 were
multiplied by 1,000.

The resting reference statistics of the other 19 participants
remained exactly unchanged.

Condition-label independence:

Replacing the condition metadata values with an arbitrary
common label did not change reference statistics.

The subject and experiment identifiers remain necessary for
reference estimation.

| Independence measurement | Verified maximum change |
|---|---:|
| Stimulation-induced resting mean change | 0.0 |
| Stimulation-induced resting SD change | 0.0 |
| Other-participant resting mean change | 0.0 |
| Other-participant resting SD change | 0.0 |

These are exact zero changes.

The independence tests do not establish that every downstream
evaluation protocol is automatically free from leakage.

#### Automated validation

Execute:

```bash
python -m pytest tests/test_normalization.py -v
```

Verified result on 2026-12-10:

```text
61 passed in 0.50s
```

The tests cover mathematical correctness, numerical safeguards,
reference independence, configuration behaviour, and data
preservation.

The official D6 acceptance tests are:

```bash
python -m pytest     tests/test_normalization.py::test_stimulation_does_not_change_rest_statistics     tests/test_normalization.py::test_other_subject_does_not_change_rest_statistics     tests/test_normalization.py::test_normalisation_enabled     tests/test_normalization.py::test_normalisation_disabled     -v
```

Verified result:

```text
4 passed in 0.20s
```

These four cases are included within the 61-test D6 suite.

#### Complete regression testing

Execute:

```bash
python -m pytest -v
```

Verified local result:

```text
189 passed, 2 warnings in 4.86s
```

| Component | Passed tests |
|---|---:|
| D2 dataset loading | 9 |
| D3 preprocessing | 15 |
| D4 windowing | 39 |
| D5 signal quality | 38 |
| D6 normalisation | 61 |
| E1-E3 evaluation and modelling | 27 |
| Total | 189 |

The two warnings originate from intentionally invalid KFold
splitting strategies used in evaluation leakage-detection tests.

Both corresponding tests passed.

No regression was detected in the previous 128-test suite.

#### Full-size synthetic integration validation

The validation uses the integration feature table generated
by the walkthrough notebook:

```text
data/stub/processed/features_integration.parquet
```

The recording metadata reflects the actual recording inventory
and windowing structure.

The numerical feature values are synthetic.

Execute:

```bash
python -m scripts.validate_normalization
```

| Property | Verified result |
|---|---:|
| Participants | 20 |
| Resting windows | 7,055 |
| Auditory windows | 7,079 |
| Total windows | 14,134 |
| Numerical features | 170 |
| Metadata columns | 5 |
| Input shape | (14134, 175) |
| Output shape | (14134, 175) |
| Subject-feature combinations | 3,400 |
| Numerical values transformed | 2,402,780 |
| Resting means | 3,400 |
| Resting SDs | 3,400 |
| Zero-SD fallbacks | 0 |
| NaN outputs | 0 |
| Infinite outputs | 0 |

All participants have available resting observations.

#### Independent numerical verification

The reference statistics and complete transformation were
independently reproduced using NumPy.

Absolute and relative validation tolerances are both 1e-10.

| Comparison | Maximum absolute error |
|---|---:|
| Resting mean calculation | 5.551115123126e-17 |
| Resting SD calculation | 1.110223024625e-15 |
| Normalisation transformation | 3.552713678801e-15 |
| Normalised resting mean from zero | 6.335170931477e-17 |
| Normalised resting SD from one | 1.332267629550e-15 |

All measured errors are below the specified absolute tolerance.

The remaining discrepancies are consistent with floating-point
rounding.

The reference independence experiments require exact equality.

#### Numerical diagnostics

| Measurement | Verified result |
|---|---:|
| Minimum positive resting SD | 0.851940484008 |
| Maximum resting SD | 1.12646710444 |
| Minimum normalised value | -5.230941 |
| Maximum normalised value | 5.086768 |
| Reference calculation time | 0.0208 s |
| Normalisation time | 0.0367 s |
| Complete validation time | 0.4897 s |

Execution times are descriptive local measurements.

The feature magnitudes reflect synthetic data rather than
physiological EEG measurements.

#### Diagnostic output contracts

The full-size validation generates three CSV files under
`results/diagnostics/`.

| File | Rows | Purpose |
|---|---:|---|
| `normalization_reference_statistics.csv` | 3,400 | Participant-feature reference statistics |
| `normalization_subject_summary.csv` | 20 | Participant-level numerical diagnostics |
| `normalization_validation_summary.csv` | 1 | Overall validation results |

The original integration feature table remains unchanged.

No additional full-size normalised Parquet file is generated.

These diagnostics are independent D6 validation outputs,
not additions to the mandatory B5 classification result contracts.

#### Reference statistics CSV schema

| Column | Description |
|---|---|
| `subject` | Participant identifier |
| `feature` | Feature name |
| `feature_family` | Feature family |
| `rest_windows` | Resting window count |
| `auditory_windows` | Auditory window count |
| `rest_mean_before` | Original resting mean |
| `rest_sd_before` | Original resting population SD |
| `rest_mean_after` | Normalised resting mean |
| `rest_sd_after` | Normalised resting population SD |
| `zero_sd_fallback` | Whether the zero-SD fallback was required |
| `absolute_mean_error` | Absolute deviation from zero |
| `absolute_sd_error` | Absolute deviation from expected resting SD |

The full-size reference table contains 3,400 rows and 12 columns.

#### Participant summary CSV schema

| Column | Description |
|---|---|
| `subject` | Participant identifier |
| `total_windows` | Total participant windows |
| `rest_windows` | Resting window count |
| `auditory_windows` | Auditory window count |
| `features` | Selected feature count |
| `zero_sd_fallbacks` | Number of zero-SD reference combinations |
| `minimum_rest_sd` | Minimum original resting SD |
| `maximum_rest_sd` | Maximum original resting SD |
| `maximum_absolute_rest_mean` | Maximum absolute normalised resting mean |
| `maximum_rest_sd_error` | Maximum normalised resting SD error |
| `maximum_absolute_normalised_value` | Maximum absolute transformed feature value |

The full-size participant summary contains 20 rows and 11 columns.

#### Overall validation summary

The summary contains one row recording dataset dimensions,
reference counts, numerical errors, independence results,
configuration checks, preservation checks, execution times,
numerical tolerances, and overall validation status.

The verified validation status is PASS.

#### Scientific visualisations

Execute:

```bash
python -m scripts.visualize_normalization
```

The script requires the diagnostic CSV files produced by
the validation script.

Output directory:

```text
results/figures/normalization/
```

| Figure | Purpose |
|---|---|
| `01_reference_window_counts.png` | Participant reference availability |
| `02_reference_statistics_before_after.png` | Before-and-after reference statistics |
| `03_numerical_accuracy.png` | Independent mathematical verification |
| `04_reference_independence.png` | Official independence checks |
| `05_subject_diagnostics.png` | Participant-level diagnostics |

All five figures were generated and visually reviewed.

The figures explicitly identify the numerical features as synthetic.

The generated directory is excluded from Git using:

```gitignore
/results/figures/normalization/
```

#### Reproducible execution sequence

From the repository root:

```bash
python -m pytest tests/test_normalization.py -v
python -m pytest -v
python -m scripts.validate_normalization
python -m scripts.visualize_normalization
```

The synthetic integration feature table must be available
before running the validation.

If necessary, execute the project walkthrough notebook.

#### Downstream integration — BME

The BME feature extraction implementation must provide the
complete B3 feature table, including resting and auditory
recordings.

All selected numerical feature values must be finite.

Actual extracted EEG features should be assessed for constant
references, very small resting SDs, large transformed magnitudes,
residual artifacts, and correct reference experiment identifiers.

Normalised relative-power, connectivity, and other originally
bounded features may fall outside their original numerical ranges.

The transformed quantities represent deviations from rest.

#### Downstream integration — CS-2

For auditory classification problems A, B, and C, the intended
workflow is:

```text
Complete extracted feature table
        |
        v
D6 resting-state normalisation
        |
        v
Auditory problem selection
        |
        v
Subject-wise nested cross-validation
        |
        v
Training-fold scaling and feature selection
        |
        v
Classifier training and evaluation
```

This workflow assumes that participant-specific resting
calibration is available independently of auditory evaluation
observations.

The existing classifier-level StandardScaler and feature
selection remain inside the machine-learning pipeline.

These operations must continue to be fitted using the
appropriate training-fold observations only.

No E1-E3 evaluation or model functions were modified during D6.

#### Downstream integration — MAT

The configuration switch supports comparison between normalised
and non-normalised feature representations.

Comparable auditory experiments must use consistent resting
calibration assumptions.

Changes to the reference experiment selection must be documented.

Normalisation should not be applied twice to the same features.

Successful mathematical normalisation does not establish
improved classification accuracy.

#### Downstream integration — D8

The configuration-controlled entry point is:

```python
normalise_features(table, feature_columns, config)
```

D8 must integrate this function at the appropriate
feature-processing stage.

The original extracted feature representation must remain
available for non-normalised ablation experiments.

If transformed feature tables are cached, their normalisation
state and reference configuration must be distinguishable.

No new production cache-naming contract is introduced during D6.

Automatic pipeline integration remains pending D8.

#### Held-out participant calibration

D6 reference estimation does not share numerical statistics
between participants.

However, applying D6 to a held-out participant requires that
participant's own resting calibration observations.

The intended auditory evaluation must explicitly assume
that these observations are available at inference time.

This differs from a completely uncalibrated held-out
participant evaluation protocol.

The calibration assumption must be described when reporting
classification results.

#### Control and drift experiments

The resting-state control and drift experiments use resting
observations as evaluation inputs.

Calculating reference statistics from the same observations
being evaluated can introduce evaluation information into
the transformation.

The default auditory calibration workflow must not
automatically be reused for these experiments.

An independently available calibration reference or a
non-normalised configuration must be considered separately.

The final protocol remains subject to team agreement.

#### Distinction from signal-level baseline removal

D6 operates on extracted numerical features.

It does not introduce additional continuous EEG baseline removal.

Existing D3 preprocessing remains unchanged.

The additional signal-level baseline removal request remains
deferred pending methodological clarification.

D6 must not be described as event-related baseline correction.

No stimulus-locked ERP analysis or ERP component extraction
has been performed.

#### Scientific limitations

- The full-size validation uses synthetic numerical features.
- Actual physiological feature validation remains pending BME.
- Overlapping resting windows are not independent observations.
- Reference estimation assigns equal weight to windows rather
  than individual recordings or conditions.
- Resting artifacts may affect reference statistics.
- Constant features require a mean-centering fallback.
- Very small nonzero SDs may produce large transformed values.
- Independence tests do not prove that every evaluation
  protocol is free from leakage.
- Classification performance improvements remain unverified.
- Automatic production pipeline integration remains pending D8.

#### Compatibility and configuration changes

| Interface | D6 status |
|---|---|
| B1 — Recording identifiers | Unchanged |
| B2 — Loading and cleaning | Unchanged |
| B3 — Feature table | Existing contract implemented |
| B4 — Models | Unchanged |
| B5 — Classification result files | Unchanged |
| B6 — Evaluation metrics | Unchanged |
| B7 — Configuration | Added `features.rest_normalise` |
| Production run-command integration | Pending D8 |

No existing production function signature has been changed.

#### Final D6 acceptance summary

| Acceptance or validation requirement | Result |
|---|---|
| Per-participant resting mean calculation | PASS |
| Per-participant resting SD calculation | PASS |
| Correct normalisation transformation | PASS |
| Stimulation independence | PASS |
| Participant independence | PASS |
| Condition-label independence | PASS |
| Configuration enabled | PASS |
| Configuration disabled | PASS |
| Metadata preservation | PASS |
| Original input preservation | PASS |
| Full-size synthetic validation | PASS |
| D6 automated tests | 61/61 |
| Dedicated acceptance tests | 4/4 |
| Complete local regression tests | 189/189 |
| Diagnostic CSV generation | 3/3 |
| Scientific figure generation and review | 5/5 |

The official D6 software implementation and acceptance
requirements have been satisfied.

Validation using actual physiological features and automatic
production pipeline integration remain subsequent activities.

Further mathematical definitions, scientific interpretation,
participant-level diagnostics, and reproducibility instructions
are documented in `README.md`.

### D7 implementation — Optional empirical mode decomposition

D7 implements independent empirical mode decomposition (EMD)
for each EEG channel using the EMD-signal package (PyEMD).

#### Public functions

Module: `src/preprocess/emd.py`

| Function | Contract |
|---|---|
| `decompose_channel(channel)` | Accepts a finite one-dimensional signal and returns IMFs of shape `(K, N)` and residue of shape `(N,)`. |
| `reconstruct_channel(imfs, residue, drop_imfs)` | Reconstructs the signal while excluding the selected zero-based IMF indices and preserving the residue. |
| `apply_emd(signal, drop_imfs)` | Processes each of the four EEG channels independently and returns a signal of unchanged shape. |

Inputs are not modified. Constant and monotonic channels
are preserved as residue. Unavailable IMF indices are ignored.

#### Configuration

The existing configuration in `configs/default.yaml` is:

```yaml
preprocess:
  emd:
    enabled: false
    drop_imfs: [0]
```

- `enabled: false` preserves conventional D3 preprocessing.
- `enabled: true` enables independent channel-wise EMD.
- `drop_imfs: [0]` excludes the first extracted IMF.
- `drop_imfs: []` retains all IMFs and the residue.

The public `preprocess(signal, fs, config)` interface
remains unchanged.

#### Pipeline integration

Processing order:

1. Resampling when required.
2. Linear detrending.
3. Notch filtering.
4. Bandpass filtering.
5. Optional channel-wise EMD.
6. D4 duration truncation and windowing.
7. Feature extraction and subsequent D6 normalisation.

EMD does not change the sampling frequency, channel order,
signal duration or downstream feature-table contract.

#### Component removal rule

The first IMF is selected as a reproducible experimental
removal rule because early IMFs often contain rapid oscillations.

This does not establish that the first IMF represents noise
or physiological artifacts.

EMD remains disabled by default because removing the first
IMF can also remove informative EEG activity.

#### Scientific validation

| Requirement | Verified result |
|---|---|
| Dedicated EMD tests | 83/83 passed |
| Complete local regression tests | 272/272 passed |
| Controlled synthetic experiments | 5/5 completed |
| Real EEG recordings | 240/240 |
| Participants | 20 |
| Channel decompositions | 960/960 |
| Numerical EEG values | 23,162,396 |
| Extracted IMFs | 10,925 |
| Residues | 960 |
| Maximum full reconstruction error | 4.44e-16 |
| Maximum removal reconstruction error | 2.27e-13 |
| Principal diagnostic CSV files | 8 |
| Scientific figures | 12 |

Three synthetic experiments improved relative to their
known clean references, while two degraded.

Real EEG results showed median beta power retention of
52.72% and median gamma power retention of 0.88%.

The real recordings do not provide known artifact-free
references. Signal modification must not be interpreted
as verified physiological artifact removal.

#### Computational performance

The original complete sequential benchmark reported:

- Core EMD runtime: 91.818 seconds.
- Mean core runtime per recording: 0.383 seconds.
- Complete validation runtime: 104.686 seconds.

After refactoring, the repeated full benchmark reported:

- Core EMD runtime: 92.300 seconds.
- Mean core runtime per recording: 0.385 seconds.
- Complete validation runtime: 105.148 seconds.

These are machine-specific measurements, not guaranteed
execution times or evidence of a performance difference.

The refactoring preserved the scientific results.

#### Reproducibility

```bash
python -m pytest -q
python -m scripts.validate_emd_synthetic
python -m scripts.validate_emd --limit 3
python -m scripts.validate_emd
python -m scripts.visualize_emd
```

Diagnostic tables are generated in `results/diagnostics/`.
Scientific figures are generated in `results/figures/emd/`.

Generated outputs are excluded from Git.

#### Downstream requirements

For M6, compare EMD-disabled and EMD-enabled configurations
using the same subject-wise evaluation protocol.

Features and resting-state reference statistics must be
recomputed independently for each preprocessing condition.

Classification improvements remain unverified.

D8 production run-command integration remains pending.

No conventional ERP analysis or ERP component extraction
has been performed.

Further methodology, experimental results and limitations
are documented in `README.md`.


### D8 implementation — Unified pipeline execution

The root-level `run.py` provides the standard fixed-parameter
baseline execution.

    python run.py

#### Command-line interface

| Argument | Behaviour |
|---|---|
| `--config` | Select an alternative YAML configuration |
| `--results` | Select an explicit classification output directory |
| `--skip-download` | Use an existing prepared dataset |

The default CLI output directory is `results/baseline/`.
An explicit `--results` value overrides this destination.

Existing classification summaries are protected against
accidental overwriting.

#### Configuration contract

The existing `models` section defines classifier availability
and optimisation grids.

The `baseline` section provides fixed pipeline parameters
for each selected classifier.

Every requested baseline classifier must have a non-empty
parameter dictionary.

The `run.problems` setting selects problems a, b and c.
The `run.features` setting supports all and bandpower.
The configured `features.rest_normalise` value determines
the normalisation condition used by the baseline runner.

#### Evaluation interface

The module `src/evaluate/baseline.py` provides
`predict_fixed(X, y, groups, pipeline)`.

The implementation uses leave-one-subject-out evaluation
with a fresh cloned classifier pipeline for every outer fold.

The returned DataFrame preserves input-row order and
contains subject identifiers, true labels, predicted
labels and class probability columns.

The existing `run_experiment` interface accepts an optional
keyword-only `fixed_params` argument.

- `fixed_params=None` preserves nested cross-validation.
- A non-empty parameter dictionary selects fixed evaluation.

Existing E5 and E7 callers retain their optimisation behaviour
when they omit the new argument.

#### Output contract

The standard baseline identifier is:

    {problem}__{features}__{model}__{normalisation}__baseline

The default execution produces 15 experiments, 15 prediction
files, 15 participant-metric files and a 30-row summary.

Baseline and optimised experimental outputs remain separate.

Existing feature-table, recording-exclusion and metric
interfaces are preserved.

#### Download recovery

The downloader applies a shared three-attempt limit across
retryable HTTP failures and interrupted network transfers.

Temporary-file cleanup, checksum validation and replacement
of verified files are preserved.

#### Validation outcome

- 26 dedicated D8 integration and baseline tests passed.
- Seven download recovery tests passed.
- All 408 regression tests passed.
- All 241 required dataset files were verified.
- All 240 EEG recordings were converted.
- All 15 fixed-baseline experiments completed.
- All 31 classification CSV files matched the reference run.
- Exactly 3,068,920 feature and classification cells agreed.

The temporary clone reused the existing Python environment
and resumed interrupted dataset acquisition.

The prepared-data execution took 8 min 19 s.
The resumed execution took 18 min 32 s.

These timings exclude a complete uninterrupted cold-start
measurement. Google Colab validation remains part of D11.

Further execution instructions and scientific limitations
are documented in README.md.

### D9 implementation — Preprocessing figures

Execution from the repository root:

    python -m scripts.visualize_d9

Implementation: scripts/visualize_d9.py

Tests: tests/test_visualize_d9.py

D9 reuses the established data-loading, D3 preprocessing,
D7 EMD and M1 figure-style interfaces.

It generates three report-ready figures in
results/figures/d9/, each in 300-DPI PNG and PDF formats.

The demonstration uses s01_ex05, channel F8, at 200 Hz,
with the fixed 10–14 second display interval.

Filtering, Welch PSD estimation and EMD decomposition
operate on the complete recording.

Validation outcomes:

- Three figures and six output files generated.
- 55.9861 dB reduction in PSD at 50 Hz.
- Fifteen IMFs and residue displayed without IMF removal.
- Maximum reconstruction error of 4.44e-16 µV.
- Seven dedicated tests passed.
- All 365 regression tests passed.
- All PNG resolution and PDF format checks passed.
- Final visual inspection passed.

No existing scientific processing interfaces were changed.

The figures support the D10 preprocessing report section
and M10 final results presentation.

### D10 implementation — Data and preprocessing report

D10 documents the established D1-D9 methodology for
integration into the shared scientific report.

The report describes dataset acquisition, preprocessing,
windowing, signal quality, recording exclusions,
resting-state normalisation and optional EMD.

The three final D9 figures use the D7 colour palette
and enhanced scientific annotations introduced in
commit 346ec93.

The scientific settings and reported numerical results
remain consistent with the existing implementation
and default configuration.

The report was delivered to Zoe in editable Word and
PDF formats on 2026-12-20.

Report handover and acceptance into the shared draft
were confirmed by Zoe on 2026-12-20. D10 is complete.

No production interfaces or configuration schemas
were changed.


### D12 implementation — Data and preprocessing presentation

Prepared concise and extended presentations containing
the established D2-D10 scientific methodology.

The presentation materials were delivered to Zoe and
integrated into the shared team PowerPoint.

The allotted presentation time was agreed and
the timed rehearsal was completed.

No production interfaces or scientific settings changed.

D12 acceptance requirements are satisfied.

### D11 Phase 1 — Colab reproducibility

The reproduction notebook is located at
`notebooks/reproduce_d11.ipynb`.

#### Source and execution environment

The notebook performs an anonymous clone of the public
GitHub repository and verifies the complete D8 commit ID.

`ab11c0ab70f2422c1b43bdbd2c2231b3d2fd9d43`

The execution environment is created inside a temporary
Colab session directory.

The notebook creates an isolated Python environment using
`venv --without-pip` and installs dependencies using the
host interpreter's `pip --python` interface.

Scientific subprocesses use the non-interactive Matplotlib
`Agg` backend. Dependency compatibility, scientific
imports and figure rendering are checked before execution.

#### Pipeline interface

The notebook invokes the standard D8 entry point using
an isolated results directory.

    python -u run.py --results <isolated_results_directory>

The pipeline retains the fixed classifier parameters,
recording exclusions, feature definitions and subject-wise
evaluation procedure defined by the validated D8 revision.

The E5 and E7 optimisation workflows remain separate.

#### Validation requirements

The notebook checks the following expected properties.

- 15 unique fixed-baseline experiments.
- 31 classification CSV files.
- 30 consolidated summary rows.
- 7,020 prediction rows per classifier for problem A.
- 3,539 prediction rows per classifier for problem B.
- 3,363 prediction rows per classifier for problem C.
- 20 eligible participants for problems A and B.
- 19 eligible participants for problem C.
- Exclusion of the duplicate recording s06_ex10_s00.
- Unique prediction identifiers.
- Finite and normalised class probabilities.
- Agreement between participant metric aggregates and
  consolidated summary statistics.

The comparison against the macOS D8 reference contains
30 mean accuracy values expressed as percentages rounded
to three decimal places.

The comparison tolerance is 0.000500001 percentage points.

#### Export interface

The notebook generates `/content/D11_Colab_Validation.zip`.

| Archive location | Contents |
|---|---|
| `baseline/predictions/` | 15 prediction CSV files |
| `baseline/` | 15 participant metric CSV files |
| `baseline/summary.csv` | Consolidated classification results |
| `features/features_w4_o50_emdoff.parquet` | Extracted EEG feature table |
| `default.yaml` | Scientific configuration |
| `environment.txt` | Resolved dependency versions |
| `comparison.csv` | Reference and observed accuracies |
| `run.json` | Execution metadata and runtime |

The archive contains 36 files. ZIP integrity and the
presence of required files are verified before download.

#### Recorded validation

The fresh Colab validation on 25 December 2026 used
Python 3.13.18 and two logical x86_64 CPUs.

The measured execution time through numerical comparison
was 2,437.25 seconds.

Twenty-two of the 30 mean accuracies matched the rounded
macOS reference. The maximum absolute difference was
approximately 1.667 percentage points.

Controlled macOS experiments using Colab features and
scikit-learn 1.10.0 preserved the predicted labels from
the corresponding scikit-learn 1.9.1 controlled execution.

The remaining cross-platform differences are documented
and their precise cause remains unresolved.

No existing scientific algorithms, production interfaces
or shared dependency requirements were modified.

D11 remains open pending final report-wide reproduction.

## Change log

| What changed | Who | Team told? |
|---|---|---|
| 2026-12-09 — D3: Added notch_q=30 and Butterworth filter_order=4. Documented linear detrending and zero-phase SOS filtering. No function interface changes. | Giannis (CS-1) | Yes |
| 2026-12-10 — D4: Implemented configurable duration truncation and sliding-window segmentation. Added truncate_signal() and window_recording() supporting functions. Existing B2 interface and B7 configuration schema unchanged. Validated all 240 recordings and generated 14,134 complete EEG windows. | Giannis (CS-1) | Yes |
| 2026-12-10 — D5: Implemented dataset-wide EEG quality assessment, channel-specific exploratory SD outlier detection, and matched spectral comparison against Filtered_Data. Assessed all 240 recordings and 960 recording-channel combinations. Compared eight matched reference recordings and generated four diagnostic CSV files and 13 scientific figures. Existing B1-B7 production interface contracts and configuration schema unchanged. No automatic data exclusions introduced. | Giannis (CS-1) | Yes |
| 2026-12-10 — E3: Added config key `models.<name>` (values to tune per classifier). No function interface changes. | Manos (CS-2) | Not yet |
| 2026-12-10 — D6: Implemented configurable per-subject resting-state feature normalisation using EX01 and EX02, population SD (ddof=0), and independent participant-feature reference statistics. Added `features.rest_normalise` and the supporting `compute_rest_statistics()` and `normalise_features()` functions. Preserved the existing B3 feature-table contract. Passed 61 D6 unit tests, all four dedicated acceptance tests, and 189 complete regression tests. Validated 14,134 synthetic windows, 170 features, 3,400 subject-feature reference combinations, and 2,402,780 numerical feature values. Generated three diagnostic CSV files and five scientific figures. Real EEG feature validation and D8 integration remain pending. | Giannis (CS-1) | Yes |
| 2026-12-11 — D7: Implemented optional independent channel-wise EMD, complete reconstruction and configurable first-IMF removal. EMD remains disabled by default. Validated five synthetic experiments, 240 real EEG recordings and 960 channel decompositions. Passed 83 dedicated EMD tests and 272 regression tests. Generated eight principal diagnostic CSV tables and twelve scientific figures. Refactored the D7 implementation while preserving scientific results. Existing preprocessing and feature-table interfaces remain unchanged. M6 classification evaluation and D8 integration remain pending. | Giannis (CS-1) | Yes |
| 2026-12-12 — M1: Added the shared figure style: `configs/figure.mplstyle` and `src/figure_style.py` (`use_style()`, `save_figure()`, `add_chance_line()`, fixed colour-blind-safe colours per condition and conduction, chance levels, labels). Example in `docs/figures/style_example.png` (`python -m scripts.example_figure`). No existing interface changed. | Giorgos (MAT) | Not yet |
| 2026-12-19 — D8: Added unified run.py execution, configuration-driven experiment selection and bounded HTTP download retries. Passed 9 pipeline tests, 5 retry tests and 358 complete regression tests. Validated independent dataset acquisition and controlled end-to-end execution in a fresh clone. Exact agreement across 2,586,322 feature and classification cells. Full E5 execution remains pending. | Giannis (CS-1) | Yes |
| 2026-12-20 — D9: Added three report-ready preprocessing figures using shared M1 styling, 300-DPI PNG and PDF exports. Validated 55.9861 dB PSD reduction at 50 Hz and complete EMD reconstruction. Passed 7 dedicated tests and 365 regression tests. No existing scientific processing interfaces changed. | Giannis (CS-1) | Not yet |
| 2026-12-20 — D9 refinement: Harmonized preprocessing figures with the D7 colour palette and added scientific annotations, IMF frequency peaks and reconstruction diagnostics. Preserved numerical results. Passed 7 dedicated tests and 365 regression tests at commit 346ec93. | Giannis (CS-1) | Zoe notified through D10 handover |
| 2026-12-20 — D10: Prepared the scientific data and preprocessing report, including final D9 figures, methodology, unusual recording durations, configuration parameters and scientific limitations. Delivered editable Word and PDF versions to Zoe. Shared-draft acceptance confirmed by Zoe. D10 completed. | Giannis (CS-1) | Zoe notified |
| 2026-12-20 — D12: Prepared three-slide and ten-slide data and preprocessing presentations using the final D9 figures and D10 methodology. Delivered to Zoe, confirmed integration into the shared PowerPoint and completed the timed rehearsal. D12 completed. | Giannis (CS-1) | Zoe notified |
| 2026-12-25 — D8 revision: Introduced five fixed classifier baselines with subject-wise evaluation and isolated outputs. Preserved E5 and E7 optimisation grids. Extended download recovery to interrupted transfers. Completed 15 real-data experiments and verified exact agreement across 3,068,920 cells. All 408 regression tests passed. | Giannis (CS-1) | Not yet |
| 2026-12-25 — D11 Phase 1: Added the Google Colab reproduction notebook for five fixed classifier baselines. Validated 15 experiments, 31 classification CSV files and 30 summary rows in 2,437.25 seconds. Documented cross-platform numerical differences and the 36-file validation archive. Full report reproduction remains pending. | Giannis (CS-1) | Not yet |
