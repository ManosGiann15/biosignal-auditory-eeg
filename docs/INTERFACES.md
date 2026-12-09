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

**Main settings:** all features, all four classifiers, compared with the person's rest, 4 s windows with 50% overlap,
EMD off. (If decision 2 changes, these change too.)

| # | Run | Question it answers | Problems | Settings | How many | Task |
|---|---|---|---|---|---|---|
| 1 | Code check | Does our code work? | `control` | band power, logistic regression, no rest comparison | 1 | E4 |
| 2 | Baseline | What does a simple model get? | `a` | same as run 1 | 1 | E4 |
| 3 | Model comparison (**main results**) | How well can each classifier do? | `a`, `b`, `c` | all features; 4 classifiers, each with and without rest comparison | 24 | E5 |
| 4 | Window size | Does window length or overlap matter? | `a`, `b`, `c` | main settings with 2, 4, 8 s and 0%, 50% (4 s / 50% is already in run 3) | 60 | M5 |
| 5 | EMD | Does EMD cleaning help? | `a`, `b`, `c` | main settings, EMD on | 12 | M6 |
| 6 | Time-order check | Can time passing alone be detected? | `drift` | main settings | 4 | M8 |
| | | | | **Total** | **102** | |

Then we study the results:

| Step | Uses | Task |
|---|---|---|
| Luck (shuffle) test | the 12 main-settings results for `a`, `b`, `c` and the 4 of run 6, 500 shuffles each | E7, M8 |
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

- `model_name`: `logreg`, `lda`, `svm`, `rf`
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
cv: {inner_splits: 5, n_jobs: -1}
permutation: {n: 500}
```

Run with: `python run.py <download|features|experiments|figures|all> --config configs/default.yaml`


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




## Change log

| What changed | Who | Team told? |
|---|---|---|
| 2026-12-09 — D3: Added notch_q=30 and Butterworth filter_order=4. Documented linear detrending and zero-phase SOS filtering. No function interface changes. | Giannis (CS-1) | Yes |
| 2026-12-10 — D4: Implemented configurable duration truncation and sliding-window segmentation. Added truncate_signal() and window_recording() supporting functions. Existing B2 interface and B7 configuration schema unchanged. Validated all 240 recordings and generated 14,134 complete EEG windows. | Giannis (CS-1) | Yes |
