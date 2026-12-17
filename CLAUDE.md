# CLAUDE.md — shared context for every teammate's Claude session

5-person MSc team (NTUA MasterTEAM, course "Biosignal Acquisition and Processing"), Assignment #4
**"Brain activity under auditory stimulation"**. Source of truth: `docs/Assignments_Instructions_2026-2027.pdf`
(only "General Information" and "Assignment #4" apply). Lecture slides: `docs/slides/`.
The report template (`docs/report_template.*`) has **not been added yet**.

## How Claude should help here
**The repo is a skeleton. Each member implements their own module.**
- **Do not implement a module, or any part of one, unless its owner asks for it.** If you don't know who you are
  talking to or which module is theirs, ask.
- "Explain", "review" or "why does this fail" is not a request to write the code.
- Do not fill in another member's module to make yours run. Agree on the interface and use a small fake input.
- Do not write report prose.

## Goal
A reproducible Python pipeline plus figures/tables that answer every point of the assignment.
**Correctness over breadth.**

Deliverables (from the PDF): report on the template, sent 3 business days before the presentation; code as an
executable or Colab so lecturers can replicate results; a README. Each member's contribution must be clear in the
presentation. AI use is allowed but references and claims are checked.

## Dataset
PhysioNet auditory-eeg 1.0.0 (https://physionet.org/content/auditory-eeg/1.0.0/).
20 subjects, OpenBCI Ganglion, 4 channels (T7, F8, Cz, P4), 200 Hz, reference left ear (ground right ear).

| Experiment | Condition | Files per subject |
|---|---|---|
| ex01 / ex02 | resting, eyes open / closed | 3 sessions each |
| ex05 / ex06 / ex07 | native / non-native / neutral music, in-ear | 1 |
| ex08 / ex09 / ex10 | native / non-native / neutral music, bone conduction | 1 |

About one 2-min segment per subject per condition. **Input = `Segmented_Data` (trimmed, unfiltered)**; we do our
own preprocessing. `Filtered_Data` is only a sanity check.

### Facts to keep in mind (checked against the files / README)
- `Segmented_Data` columns are `index,T7,F8,Cz,P4`; `Filtered_Data` columns are `index,P4,Cz,F8,T7`
  (reversed). Always select channels **by name**.
- Raw values carry large DC offsets (hundreds to >1000 µV).
- Not all segments are exactly 2 min: s03_ex07, s05_ex05, s17_ex10 are longer (consider capping at 120 s
  to keep classes balanced), s20_ex01_s03 is only 75 s.
- **`s06_ex10` is an exact copy of `s05_ex10`** in the published dataset. It is left out of every result
  (`exclude_recordings` in the config), so subject 6 is also left out of problem (c).
- **Task order was identical for every subject**: ex05→06→07→08→09→10. Conduction method and music type are
  therefore confounded with time (fatigue, drowsiness, electrode drift). No analysis can separate them.
- Non-native song depends on mother tongue (Italians heard Arabic, everyone else Italian). Neutral music is the
  same instrumental track for all.
- `Subjects.csv` has **no fluency column**: only a free-text comment "Fluent in Italian" for S11, S17 (Arabic
  speakers, so their non-native song) and S19 (listed as Italian mother tongue, so it is unclear what it means).
- Mother tongues: 8 Italian, 8 Arabic, 2 English, 1 Latvian, 1 Urdu.

## Classification problems
- (a) in-ear vs bone conduction (ex05–07 vs ex08–10). Positive class = bone.
- (b) native vs non-native vs neutral, in-ear (ex05–07)
- (c) same, bone conduction (ex08–10)

Then: does conduction method change music-type discriminability (compare b vs c with a paired test across
subjects); most important features per problem + neurophysiological interpretation; limitations (4 electrodes,
20 subjects).

## Non-negotiable methodology
- EEG identifies the subject in this dataset, so **every split is by subject** (leave-one-subject-out or
  GroupKFold on subject). Windows from one recording never cross train/test.
- Scaling, feature selection and hyperparameter tuning live **inside an sklearn Pipeline fitted per training
  fold** (nested CV for tuning). Write a test in `tests/` that fails if any subject appears in both train and test.
- Report accuracy, sensitivity, specificity, F1 (macro one-vs-rest for 3-class) as **mean ± SD across folds**,
  compared to chance (50% / 33%) with a **permutation test**. Permute labels of whole recordings within each
  subject, never of single windows.
- **No ERP / evoked analysis** (assignment footnote: the data does not support it).
- Per-subject normalisation against that subject's own resting recordings is allowed: it uses no labels.

## Pipeline
load → resample / band-pass + 50 Hz notch → detrend → baseline removal (test rest normalisation) → optional EMD
per channel → windowing (length/overlap are parameters; start 4 s / 50 %) → features (absolute + relative band
power delta–gamma, band ratios, spectral entropy, Hjorth, statistical moments, connectivity over the 6 channel
pairs per band: coherence, PLV, wPLI) → classifiers (logistic regression, LDA, SVM-RBF, random forest, KNN; gradient
boosting optional) → evaluate at **window level and recording level** (majority vote).

## Repo layout and module interfaces
One owner per module. Change an interface only after telling the team.

| Path | Owner | In → Out |
|---|---|---|
| `src/data/` | TBD | PhysioNet → manifest DataFrame `[subject, experiment, session, path]`; `load_signal(path)` → array `(4, n_samples)` µV, order T7,F8,Cz,P4 |
| `src/preprocess/` | TBD | `(4, n)` + config → `(4, n)` filtered signal; `sliding_windows(x, fs, length_s, overlap)` → `(n_windows, 4, L)` |
| `src/features/` | TBD | signal → feature table: one row per window, id columns `subject, experiment, session, window`, feature columns `family__location__band` |
| `src/models/` | TBD | model name + config → `(sklearn Pipeline, param_grid)` |
| `src/evaluate/` | TBD | feature table + pipeline → predictions, per-fold metrics, permutation p, statistics, figures |

Still to be written: `configs/` for all parameters (no magic numbers in code), one run script as the single entry
point, `results/` with one CSV per experiment, `notebooks/` with the figures and a Colab notebook that clones the
repo and reproduces every table. These shared pieces need an owner too.

## Conventions
- Run everything from the repo root. Python ≥ 3.10 (Colab). `pip install -r requirements.txt`.
- Keep code simple and readable: each teammate must be able to explain their part. Plain functions over classes.
- **Ask before adding heavy dependencies or doing big refactors.** (No MNE / deep-learning frameworks so far.)
- Fixed random seeds. Never commit `data/` or the course PDFs.
- Run `python -m pytest` before committing.
- Never pick the "best" classifier or feature set on the outer-fold scores and then present that score as an
  unbiased estimate. There is no single primary classifier (team decision, S0): report all five, and if one is
  called best, say it was chosen after seeing the scores.
