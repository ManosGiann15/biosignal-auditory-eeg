# Tasks — Assignment #4

Tick a box when its "done when" check passes. Tasks are in dependency order, with no dates.
**⛔ = someone in another workstream is waiting for this task.** Do those first.

**How to use this file:** find your section, read your brief, then work down your tasks. Each has a plain explanation, suggested steps and a check that tells you it is finished. The steps are a guide; the check is what counts. The letter in a task number says whose it is: D = CS-1, E = CS-2, F = BME, M = MAT, N = NUR, S = everyone.

## Team

| Code | Name | Background | Python (assumed, please correct) | Own | Shared | Total |
|---|---|---|---|---|---|---|
| CS-1 | Giannis | computer science | comfortable | 30 h | 9 h | 39 h |
| CS-2 | Manos | computer science | comfortable | 30 h | 9 h | 39 h |
| BME | Mhtsos (team lead) | biomedical engineering | working knowledge | 30 h | 9 h | 39 h |
| MAT | Giorgos | materials engineering | working knowledge | 30 h | 9 h | 39 h |
| NUR | Zoe | nursing | none needed | 30 h | 9 h | 39 h |

Hours are estimates. If a task runs far over, split it and move a piece to someone who is ahead.
If MAT is new to Python: swap M4 with D5 (both 2 h) and pair with CS-2 on M7.

## Order of work

- **First:** S0, all together. Nothing else starts until it is done.
- **Right after S0, in parallel:** D1, D2, D3, D4, E2, F1, M1, M2, N1, N6.
- **Longest dependency chain** (34 h of back-to-back work, so delays here delay everything):
  S0 → D1 → F2 → F5 → F6 → F7 → E5 → M5 → M10 → M11 → M12 → N12 → S3
- **Report and code** are due 3 business days before the presentation, so S2 must finish before then.

## The three problems

When a task says (a), (b) or (c), it means one of the things the computer has to guess from the brain signal:

| Problem | The question | Recordings | Pure luck |
|---|---|---|---|
| (a) | In-ear earphones or bone conduction? | ex05–ex10 | 50% |
| (b) | With **in-ear** earphones: song in own language, foreign language, or neutral music? | ex05–ex07 | 33% |
| (c) | The same three, with **bone conduction** | ex08–ex10 | 33% |

"(b) vs (c)" asks whether the music types are easier to tell apart with one kind of headphone than the other.
All recordings and planned runs are listed in `docs/INTERFACES.md`, under "The experiments".

## Words used below

| Term | Meaning |
|---|---|
| Window | a short piece of a recording (e.g. 4 s) |
| Feature | one number computed from a window, e.g. alpha power at Cz |
| Band | a frequency range: delta, theta, alpha, beta, gamma |
| Connectivity | how similarly two electrodes behave |
| Classifier / model | a program that learns to guess the condition from the features |
| Cross-validation (leave one subject out) | train on 19 people, test on the 20th, repeat for everyone |
| Leakage | information from the test person sneaking into training; it inflates scores |
| Chance level | the score of pure guessing: 50% for two classes, 33% for three |
| Permutation (shuffle) test | repeat with shuffled labels to see whether the real score could be luck |
| Confound | something else that changes together with the condition, such as time or tiredness |
| Ablation | turn one step on or off to see whether it matters |
| Stub data | fake data in the right format, used until the real thing is ready |
| Config | a settings file, so numbers are not buried in the code |

## Shared: start

- [x] **S0 · Freeze the interfaces** (3 h each) ⛔

  Agree on what each part of the project receives and produces. After this, everyone can work at the same time without waiting for each other's code. Do it in one meeting.

  1. Start from the interface table in `CLAUDE.md`.
  2. Write one small example (5 rows) of each file, so there is no doubt about column names.
  3. Decide how to label the three problems, how the classifiers are reported (decide now, not after seeing scores), and whether long recordings are cut to 120 s.
  4. Fill in names.

  ✅ **Done when:** `docs/INTERFACES.md` is approved by all five. It fixes: the feature parquet (`subject, experiment, condition, session, window`, then `family__location__band` columns); signal array and config keys; columns of the predictions, per-fold metrics, summary and importance files; label encoding; model reporting rule, feature set and level for (b) vs (c). `pyarrow` is in `requirements.txt`, and names are filled in below. We do not have the report template yet; it does not hold up S0 (S1 needs it).

  <sub>Owner: all five · Wait for: nothing · Waiting on you: everything · Milestone: baseline</sub>

## 1. Data and preprocessing — CS-1 (30 h)

**Your job:** You turn the raw files into clean signal that the others can use, and you make the project runnable by the lecturers.  
**You hand over:** loader, cleaning code, run script, Colab notebook, README.  
**You present:** what the data are and how they were cleaned.

- [ ] **D1 · Shared repo and stub data** (2 h) ⛔

  Put the project on GitHub and make **fake data** that looks like the real thing, so the others can start before your code is finished.

  1. Create the private repository and invite everyone.
  2. Write a script that makes random signals, a random feature table and random predictions in the agreed formats.
  3. Help each member clone it and run it once.

  ✅ **Done when:** Every member has cloned the repo and run one command that writes stub signals, features, predictions and per-fold metrics matching `INTERFACES.md`.

  <sub>Owner: CS-1 · Wait for: S0 · Waiting on you: D6, E1, F2, M3 · Milestone: baseline</sub>

- [ ] **D2 · Download script and loader** (3 h) ⛔

  Get the dataset onto any computer and read it correctly.

  1. Download `Segmented_Data` and `Subjects.csv` from PhysioNet; compare each file with `SHA256SUMS.txt`.
  2. Read subject, experiment and session from the file name (e.g. `s03_ex01_s02.csv`).
  3. Pick channels by column name, never by position (the filtered files use the reverse order).

  ✅ **Done when:** A test confirms 240 recordings, 12 per subject, checksums verified, every signal `(4, n)` in T7, F8, Cz, P4 order.

  <sub>Owner: CS-1 · Wait for: S0 · Waiting on you: D5, E4, F7 · Milestone: baseline</sub>

- [ ] **D3 · Resample, notch, band-pass, detrend** (3 h) ⛔

  Clean the signal: remove the large constant offset, slow drift and the 50 Hz mains hum, and keep the frequencies of brain activity.

  1. Use `scipy.signal`: 50 Hz notch, then a Butterworth band-pass (start with 1–45 Hz), applied forward and backward.
  2. Remove the linear trend. Add optional resampling.
  3. Plot one recording before and after and look at it.

  ✅ **Done when:** On a synthetic signal, DC and 50 Hz are attenuated by at least 30 dB and a 10 Hz tone keeps its amplitude within 5%.

  <sub>Owner: CS-1 · Wait for: S0 · Waiting on you: D5, D7, E4, F7 · Milestone: baseline</sub>

- [ ] **D4 · Windowing and duration cap** (2 h) ⛔

  Cut each recording into short overlapping pieces (windows). The classifiers learn from these pieces.

  1. Write a function with window length and overlap as settings (start with 4 s and 50%).
  2. Cut recordings longer than 120 s, if the team agreed to in S0.

  ✅ **Done when:** 120 s at 4 s / 50% gives 59 windows; length, overlap and cap come from the config; test passes.

  <sub>Owner: CS-1 · Wait for: S0 · Waiting on you: D8, E4, F7, M4 · Milestone: baseline</sub>

- [ ] **D5 · Data quality and `Filtered_Data` sanity check** (2 h)

  Check that the data are healthy and that our cleaning gives results close to the dataset authors' cleaning.

  1. Make a table of length and signal spread (SD) per channel for every recording; look at the odd ones.
  2. Plot the spectrum of our cleaned signal next to `Filtered_Data` for a few recordings. Small differences are expected because their filter is different.

  ✅ **Done when:** Table of length and per-channel SD for all 240 recordings; our spectra compared with `Filtered_Data` on at least 6 recordings and differences explained.

  <sub>Owner: CS-1 · Wait for: D2, D3 · Waiting on you: D10 · Milestone: full pipeline</sub>

- [ ] **D6 · Per-subject rest normalisation** (3 h) ⛔

  People's brains differ a lot. Express each feature **relative to the same person's resting EEG**.

  1. For each subject and feature, compute mean and SD over the rest recordings (ex01, ex02).
  2. New value = (value − rest mean) / rest SD.
  3. Make it a setting that can be turned on or off. It uses no class labels, so it does not leak.

  ✅ **Done when:** Switchable in the config; a test shows that changing stimulation data or another subject leaves a subject's rest mean and SD unchanged.

  <sub>Owner: CS-1 · Wait for: D1 · Waiting on you: D8, E5, E8, F9, M6 · Milestone: full pipeline</sub>

- [ ] **D7 · EMD per channel (optional step)** (3 h) ⛔

  Try empirical mode decomposition (EMD), which splits a signal into fast-to-slow components. The assignment suggests it for cleaning.

  1. Use the `EMD-signal` package on each channel separately.
  2. Decide which components to remove and why (the fastest often carries muscle noise), then rebuild the signal.
  3. Keep it off by default; MAT measures whether it helps.

  ✅ **Done when:** A test shows IMFs + residue rebuild the input; the rule for dropping IMFs is written down; switchable in the config; runtime for all recordings noted.

  <sub>Owner: CS-1 · Wait for: D3 · Waiting on you: D9, M6 · Milestone: full pipeline</sub>

- [ ] **D8 · Run script and configs** (3 h)

  Connect everyone's parts so the whole analysis runs with one command.

  1. Put all settings in files under `configs/`.
  2. Write `run.py`: download → clean → features → models → result files.
  3. Test it on a fresh copy of the repository, not only on your own folder.

  ✅ **Done when:** On a fresh clone, one command goes from download to the CSVs in `results/`.

  <sub>Owner: CS-1 · Wait for: D4, D6, E3, F7 · Waiting on you: D11 · Milestone: full pipeline</sub>

- [ ] **D9 · Preprocessing figures** (2 h) ⛔

  Pictures that show what the cleaning does.

  1. Raw and cleaned signal over a few seconds.
  2. Spectrum before and after (the 50 Hz peak should disappear).
  3. One recording split into EMD components.

  ✅ **Done when:** Raw vs filtered trace, spectrum before and after, and one EMD example, in the shared style.

  <sub>Owner: CS-1 · Wait for: D7, M1 · Waiting on you: D10, M10 · Milestone: results</sub>

- [ ] **D10 · Report section: data and preprocessing** (2 h) ⛔

  Write up how the data were loaded and cleaned, so someone else could repeat it.

  1. Describe the dataset files used, each processing step, its settings and why.
  2. Include your figures and mention the recordings with unusual length.

  ✅ **Done when:** Section is in the shared draft; every parameter matches the config.

  <sub>Owner: CS-1 · Wait for: D5, D9, N1 · Waiting on you: D12, S1 · Milestone: report</sub>

- [ ] **D11 · Colab notebook and README** (3 h) ⛔

  The lecturers must be able to reproduce your results. Give them a notebook that does it from nothing.

  1. Notebook cells: clone the repository, install requirements, run `run.py`, show the tables.
  2. Run it in a brand-new Colab session and compare numbers with `results/`.
  3. Write the README: what it does, how to run it, how long it takes.

  ✅ **Done when:** 'Run all' in a fresh Colab runtime reproduces every table in the report; README states the runtime.

  <sub>Owner: CS-1 · Wait for: D8, E7, F9, M5, M6, M7, M8, M9 · Waiting on you: S2 · Milestone: results</sub>

- [ ] **D12 · Slides: data and preprocessing** (2 h) ⛔

  Your part of the presentation.

  1. 2–3 slides: the dataset, the cleaning steps, one before/after figure.

  ✅ **Done when:** Slides are in the deck and rehearsed once within the time allotted.

  <sub>Owner: CS-1 · Wait for: D10 · Waiting on you: N12 · Milestone: presentation</sub>

## 2. Evaluation — CS-2 (30 h)

**Your job:** You build and test the classifiers, and make sure the scores are honest.  
**You hand over:** cross-validation, models, scores, shuffle tests, leakage test.  
**You present:** how the models were tested and how well they did.

- [ ] **E1 · Subject-wise nested CV and leakage test** (3 h)

  Build the testing method. The model must always be tested on **people it has never seen**, otherwise it just recognises the person and the scores are fake.

  1. Outer loop: leave one subject out, 20 times.
  2. Inner loop: choose model settings using only the remaining 19 subjects.
  3. Write a test that deliberately breaks the rule and check that it is caught.

  ✅ **Done when:** The test passes for outer and inner folds, and fails when given a window-level shuffled split.

  <sub>Owner: CS-2 · Wait for: D1 · Waiting on you: E3 · Milestone: baseline</sub>

- [ ] **E2 · Metrics and majority vote** (2 h)

  Turn predictions into the scores the assignment asks for.

  1. Compute accuracy, sensitivity, specificity and F1 for each left-out subject.
  2. For three classes, compute each class against the other two and average.
  3. Add the recording-level decision: the class predicted by most windows wins. Define what happens in a tie.

  ✅ **Done when:** Accuracy, sensitivity, specificity and F1 match a hand-computed binary and 3-class confusion matrix.

  <sub>Owner: CS-2 · Wait for: S0 · Waiting on you: E3 · Milestone: baseline</sub>

- [ ] **E3 · Pipeline, logistic regression, experiment runner** (3 h) ⛔

  Build the first complete model and the code that runs one experiment and saves the results.

  1. Chain: scale features → keep the best k features → logistic regression, as one sklearn `Pipeline`.
  2. Test on the fake data from D1.
  3. Save predictions, per-subject scores and a summary line.

  ✅ **Done when:** Runs on stub features and writes the files defined in `INTERFACES.md`; scaling and feature selection are pipeline steps.

  <sub>Owner: CS-2 · Wait for: E1, E2 · Waiting on you: D8, E4, E6, M4 · Milestone: baseline</sub>

- [ ] **E4 · Real baseline for (a) plus positive control** (3 h)

  First real result. Also prove the code works on something that **must** work: telling eyes-open from eyes-closed rest.

  1. Run eyes open vs closed with band-power features.
  2. Run problem (a), in-ear vs bone conduction, the same way.
  3. Share both numbers with the team. A rough early trial got about 69% on the check and about 50% on (a); do not cite those, but do not panic if (a) is low.

  ✅ **Done when:** Eyes-open vs eyes-closed rest is clearly above chance, and window- and recording-level numbers for (a) are in `results/`. A near-chance (a) is not by itself a bug.

  <sub>Owner: CS-2 · Wait for: E3, D2, D3, D4, F2 · Waiting on you: E5 · Milestone: baseline</sub>

- [ ] **E5 · LDA, SVM-RBF, random forest on (a), (b), (c)** (3 h) ⛔

  Compare several classifiers on all three problems, as the assignment asks.

  1. Add LDA, SVM with RBF kernel and random forest, each with a small set of settings to tune.
  2. Run every model on (a), (b) and (c), with and without rest normalisation.
  3. Report all of them, not only the best one.

  ✅ **Done when:** Results for 3 problems x 4 models, both levels, with and without rest normalisation.

  <sub>Owner: CS-2 · Wait for: E4, F7, D6, M2 · Waiting on you: E7, E9, M5, M6, M7, M8, M9 · Milestone: full pipeline</sub>

- [ ] **E6 · Permutation test** (3 h) ⛔

  A way to answer: could this score have happened by luck?

  1. Within each subject, shuffle which recording has which label (all windows of a recording move together).
  2. Rerun the whole cross-validation on the shuffled labels many times.
  3. p = (1 + shuffles scoring at least as high as the real one) / (1 + number of shuffles).

  ✅ **Done when:** A test shows whole recordings are relabelled within subject; on random features the result is not significant.

  <sub>Owner: CS-2 · Wait for: E3 · Waiting on you: E7, E10, M8 · Milestone: full pipeline</sub>

- [ ] **E7 · Run permutation tests on real results** (3 h) ⛔

  Apply the luck test to the real results.

  1. Time one shuffle first. A rough guide is 10 core-hours for 500 shuffles of one logistic-regression result with all features.
  2. Run on several cores or overnight, and save the shuffled scores.

  ✅ **Done when:** All 16 main-settings results (four classifiers, (a), (b), (c) and drift) have a p-value; number of permutations and runtime recorded. Budget cores: this is the slowest step.

  <sub>Owner: CS-2 · Wait for: E5, E6 · Waiting on you: D11, E11, N9 · Milestone: results</sub>

- [ ] **E8 · Leakage review of preprocessing and features** (2 h) ⛔

  A second pair of eyes on CS-1's and BME's code, looking for any place where test data influences training.

  1. Check each step: does it use other subjects, or the class labels, before the train/test split?
  2. Write down what you checked and what you found.

  ✅ **Done when:** Written checklist signed off: nothing is fitted across subjects or uses labels before the split.

  <sub>Owner: CS-2 · Wait for: D6, F7 · Waiting on you: S1 · Milestone: full pipeline</sub>

- [ ] **E9 · Figures: classifier comparison and confusion matrices** (2 h) ⛔

  Pictures of how well the classifiers did.

  1. Bar or dot plot of accuracy per model and problem, with a line at chance (50% or 33%).
  2. Confusion matrices: which classes get mixed up.

  ✅ **Done when:** One comparison figure with chance lines and confusion matrices for the three problems.

  <sub>Owner: CS-2 · Wait for: E5, M1 · Waiting on you: E11, M10 · Milestone: results</sub>

- [ ] **E10 · Report section: classification and evaluation methods** (2 h) ⛔

  Explain how the models were trained and tested.

  1. Describe the classifiers, feature selection, nested cross-validation, scores and the shuffle test.
  2. Say why splitting by subject matters for this dataset.

  ✅ **Done when:** Section is in the shared draft, including nested CV and the permutation scheme.

  <sub>Owner: CS-2 · Wait for: E6, N1 · Waiting on you: E12, S1 · Milestone: report</sub>

- [ ] **E11 · Report section: classification results** (2 h) ⛔

  Report the classification results.

  1. One table per problem: four scores as mean ± SD, chance level and p-value.
  2. State plainly which results are not better than chance.

  ✅ **Done when:** Table of mean ± SD for all four metrics with chance level and p; numbers match `results/`.

  <sub>Owner: CS-2 · Wait for: E7, E9 · Waiting on you: E12, S1 · Milestone: report</sub>

- [ ] **E12 · Slides: models and results** (2 h) ⛔

  Your part of the presentation.

  1. 3 slides: testing method (one diagram), results table, confusion matrices.

  ✅ **Done when:** Slides are in the deck and rehearsed once within the time allotted.

  <sub>Owner: CS-2 · Wait for: E10, E11 · Waiting on you: N12 · Milestone: presentation</sub>

## 3. Features — BME (30 h)

**Your job:** You turn clean signal into numbers that describe brain activity.  
**You hand over:** feature code, feature list, per-feature statistics.  
**You present:** which features were used and what differs.

- [ ] **F1 · Feature dictionary and band limits** (2 h) ⛔

  List every number you will compute from the EEG and what it means. This is the plan for your code and the base for NUR's interpretation.

  1. Fix the bands, for example delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz.
  2. For each feature write the formula, the column name and one sentence on its meaning.

  ✅ **Done when:** `docs/features.md` has a row per family: formula, parameters, column names, what it measures, caveats.

  <sub>Owner: BME · Wait for: S0 · Waiting on you: F2, N5 · Milestone: baseline</sub>

- [ ] **F2 · Band power and feature-table builder** (3 h) ⛔

  The most important features: how strong each brain rhythm is in each channel.

  1. Estimate the spectrum of each window with Welch's method.
  2. Absolute power = power inside the band (use the logarithm); relative power = band ÷ total.
  3. Write the function that turns windows into the feature table.

  ✅ **Done when:** A 10 Hz sine gives relative alpha above 0.9; output on stub signals matches the frozen schema.

  <sub>Owner: BME · Wait for: D1, F1 · Waiting on you: E4, F3, F4, F5 · Milestone: baseline</sub>

- [ ] **F3 · Band ratios and spectral entropy** (2 h)

  Two summaries of the spectrum: which rhythms dominate, and how spread out the activity is.

  1. Ratios such as theta/beta, theta/alpha and alpha/beta.
  2. Spectral entropy: low for one clear rhythm, high for noise-like signals.

  ✅ **Done when:** Tests: spectral entropy is low (below about 0.3) for a sine and near 1 for white noise; ratios match a two-tone example.

  <sub>Owner: BME · Wait for: F2 · Waiting on you: F7 · Milestone: full pipeline</sub>

- [ ] **F4 · Hjorth parameters and statistical moments** (2 h)

  Describe the shape of the signal over time, without looking at frequencies.

  1. Hjorth parameters: activity (variance), mobility (how fast it changes), complexity.
  2. Statistics: standard deviation, skewness, kurtosis.

  ✅ **Done when:** A sine gives mobility 2·sin(πf/fs) and complexity near 1; Gaussian noise gives skew and excess kurtosis near 0.

  <sub>Owner: BME · Wait for: F2 · Waiting on you: F7 · Milestone: full pipeline</sub>

- [ ] **F5 · Coherence and PLV** (3 h)

  Measure how much two electrodes act **together** (functional connectivity).

  1. Use all 6 pairs of the 4 channels, in every band.
  2. Coherence: `scipy.signal.coherence`.
  3. PLV: band-pass, take the phase with the Hilbert transform, check how stable the phase difference is.

  ✅ **Done when:** Identical signals give 1; independent noise gives clearly lower values; 6 pairs x 5 bands for each measure.

  <sub>Owner: BME · Wait for: F2 · Waiting on you: F6 · Milestone: full pipeline</sub>

- [ ] **F6 · wPLI** (3 h)

  A stricter connectivity measure that ignores instant (zero-lag) similarity, which is often caused by the shared reference and not by the brain.

  1. wPLI = |average of imaginary part of the cross-signal| / average of its absolute value.
  2. Compare it with PLV on test signals.

  ✅ **Done when:** With independent noise added to each signal, a zero-lag pair gives a low value and a 90° lag gives close to 1.

  <sub>Owner: BME · Wait for: F5 · Waiting on you: F7 · Milestone: full pipeline</sub>

- [ ] **F7 · Full feature table on real data** (2 h) ⛔

  Compute all features for all real recordings and make sure the table is sound. Everyone's results depend on it.

  1. Run on all 240 recordings and save the parquet file.
  2. Check for missing values, strange ranges and the expected number of rows and columns.

  ✅ **Done when:** No NaN or inf, expected rows per recording, column count equals the dictionary.

  <sub>Owner: BME · Wait for: D2, D3, D4, F3, F4, F6 · Waiting on you: D8, E5, E8, F8, F9, M5 · Milestone: full pipeline</sub>

- [ ] **F8 · Physiological sanity check of real features** (3 h)

  Use your biomedical knowledge: do the numbers make physiological sense?

  1. Alpha should rise when eyes close.
  2. Look for muscle noise (high gamma, especially T7 and F8) and eye movements.
  3. Check whether bone-conduction recordings show interference from the device itself.

  ✅ **Done when:** Short note: eyes-closed alpha above eyes-open in most subjects; gamma at T7/F8 inspected for muscle activity; bone vs in-ear inspected for device artefact.

  <sub>Owner: BME · Wait for: F7 · Waiting on you: F11 · Milestone: results</sub>

- [ ] **F9 · Per-feature statistics across subjects** (3 h) ⛔

  Without any classifier, check which features differ between conditions.

  1. Average each feature to one value per subject per condition.
  2. (a): Wilcoxon test. (b) and (c): Friedman test.
  3. Correct for testing many features (FDR) and report how large each difference is, not only p.

  ✅ **Done when:** One value per subject per condition; Wilcoxon for (a), Friedman for (b) and (c); FDR-corrected q and effect size saved to CSV.

  <sub>Owner: BME · Wait for: F7, D6, M2, N5 · Waiting on you: D11, F10, N8 · Milestone: results</sub>

- [ ] **F10 · Figures: band power and connectivity** (3 h) ⛔

  Pictures of the features.

  1. Band power per channel for each condition, showing variation between subjects.
  2. Connectivity as a 4×4 grid or lines between electrodes.

  ✅ **Done when:** Band power by condition and channel, and connectivity matrices, in the shared style.

  <sub>Owner: BME · Wait for: F9, M1 · Waiting on you: F11, M10 · Milestone: results</sub>

- [ ] **F11 · Report section: features** (2 h) ⛔

  Explain the features.

  1. A table of all features with formulas, plus why these were chosen for 4 channels.
  2. A short account of the sanity check and the per-feature statistics.

  ✅ **Done when:** Section and feature table are in the shared draft and match the code.

  <sub>Owner: BME · Wait for: F8, F10, N1 · Waiting on you: F12, S1 · Milestone: report</sub>

- [ ] **F12 · Slides: features** (2 h) ⛔

  Your part of the presentation.

  1. 2–3 slides: the feature families in plain words and one clear figure.

  ✅ **Done when:** Slides are in the deck and rehearsed once within the time allotted.

  <sub>Owner: BME · Wait for: F11 · Waiting on you: N12 · Milestone: presentation</sub>

## 4. Experiments and statistics — MAT (30 h)

**Your job:** You ask what changes the results, answer the in-ear vs bone question and find what the models rely on.  
**You hand over:** figure style, analysis plan, ablations, statistics, importance ranking.  
**You present:** the experiments and the in-ear vs bone answer.

- [ ] **M1 · Shared figure style** (2 h) ⛔

  Make all figures look like they belong to one report. Do this early so others use it from the start.

  1. A matplotlib style file: font sizes, figure width, export resolution.
  2. One fixed colour per condition, readable for colour-blind readers.
  3. A one-line `save_figure` function.

  ✅ **Done when:** Style file and save helper committed, colour-blind-safe condition colours fixed, one example figure shared.

  <sub>Owner: MAT · Wait for: S0 · Waiting on you: D9, E9, F10, N10 · Milestone: baseline</sub>

- [ ] **M2 · Analysis plan** (3 h) ⛔

  Write down **before seeing results** how they will be judged, so nobody picks the test that looks best.

  1. Which score and level are the main comparison for (b) vs (c), and how to correct for four classifiers.
  2. Which statistical tests, and how to correct when there are many of them.
  3. Which settings the ablations will vary.

  ✅ **Done when:** `docs/analysis_plan.md` states primary tests, multiple-comparison correction, effect sizes and ablation grid; agreed before E5 produces results.

  <sub>Owner: MAT · Wait for: S0 · Waiting on you: E5, F9, M3 · Milestone: baseline</sub>

- [ ] **M3 · (b) vs (c) paired test on stub metrics** (3 h)

  The assignment asks whether in-ear or bone conduction makes music types easier to tell apart. Prepare that test on fake data.

  1. Take each subject's accuracy for (b) and for (c): 20 pairs.
  2. Wilcoxon signed-rank test, the size of the difference and a confidence interval (e.g. bootstrap).
  3. Check the code on a 5-subject example worked by hand.

  ✅ **Done when:** Wilcoxon signed-rank, effect size and confidence interval, checked by hand on a 5-subject example.

  <sub>Owner: MAT · Wait for: M2, D1 · Waiting on you: M9 · Milestone: full pipeline</sub>

- [ ] **M4 · Ablation runner** (2 h)

  An ablation means changing one setting at a time to see what it does. Build the tool that does it.

  1. Take a list of settings, run the experiment for each, collect the scores in one table.

  ✅ **Done when:** One command runs a list of configs and collects one comparison table.

  <sub>Owner: MAT · Wait for: E3, D4 · Waiting on you: M5, M6 · Milestone: full pipeline</sub>

- [ ] **M5 · Ablation: window length and overlap** (3 h) ⛔

  Does the window length or overlap change the results?

  1. Run 2, 4 and 8 s, each with 0% and 50% overlap.
  2. Compare mainly at recording level, because window counts differ.
  3. These are comparisons to report, not a way to pick the winner afterwards.

  ✅ **Done when:** 2, 4, 8 s x 0%, 50% on all three problems; table plus a three-line conclusion.

  <sub>Owner: MAT · Wait for: M4, E5, F7 · Waiting on you: D11, M10 · Milestone: results</sub>

- [ ] **M6 · Ablation: EMD and rest normalisation on/off** (2 h) ⛔

  Do EMD and rest normalisation help?

  1. Run each problem with the switch on and off.
  2. Compare the same subjects pairwise.

  ✅ **Done when:** Paired per-subject differences for both switches on all three problems.

  <sub>Owner: MAT · Wait for: M4, D6, D7, E5 · Waiting on you: D11, M10 · Milestone: results</sub>

- [ ] **M7 · Feature importance** (3 h) ⛔

  Which features does the classifier actually rely on?

  1. For each left-out subject, shuffle one feature and measure how much accuracy drops.
  2. Rank the features and show how much the ranking varies between subjects.
  3. Remember that similar features share importance, and that importance means little if accuracy is at chance.

  ✅ **Done when:** Permutation importance on the held-out subject, ranked per problem with spread across folds; a planted feature ranks first on stub data. SHAP only if the team agrees to the dependency.

  <sub>Owner: MAT · Wait for: E5, N5 · Waiting on you: D11, M10, N8 · Milestone: results</sub>

- [ ] **M8 · Time-order control** (2 h) ⛔

  Because everyone did the tasks in the same order, a 'condition' difference might only be tiredness or drifting electrodes. Check whether time alone is detectable.

  1. Classify the first vs the third resting session with the same pipeline and shuffle test.
  2. Write what it means if it is above chance, and why a chance result does not clear the music results.

  ✅ **Done when:** Rest session 1 vs 3 run through the same pipeline with a p-value, plus a note on what this cannot rule out.

  <sub>Owner: MAT · Wait for: E5, E6 · Waiting on you: D11, M11, N9 · Milestone: results</sub>

- [ ] **M9 · (b) vs (c) on real results** (2 h) ⛔

  Answer the in-ear vs bone question with real numbers.

  1. Run your M3 test on the results of (b) and (c).
  2. Plot each subject's two accuracies joined by a line.
  3. If both are at chance, say that the comparison cannot tell much.

  ✅ **Done when:** Statistic, p, effect size and per-subject paired plot at window and recording level.

  <sub>Owner: MAT · Wait for: M3, E5 · Waiting on you: D11, M10, N9 · Milestone: results</sub>

- [ ] **M10 · Results figures and consistency pass** (3 h)

  Make the final set of result figures and check everyone's figures match.

  1. Plots for ablations, feature importance and (b) vs (c).
  2. Go through all figures: same style, labelled axes and units, readable when small.

  ✅ **Done when:** Every data figure uses the shared style, regenerates from `notebooks/` and is readable at report width.

  <sub>Owner: MAT · Wait for: M5, M6, M7, M9, D9, E9, F10, N10 · Waiting on you: M11 · Milestone: results</sub>

- [ ] **M11 · Report section: experiments and statistics** (3 h) ⛔

  Report your experiments.

  1. What was varied, what changed, the (b) vs (c) answer, the top features and the time-order check.

  ✅ **Done when:** Ablations, (b) vs (c), importance and the time-order control are in the shared draft.

  <sub>Owner: MAT · Wait for: M8, M10, N1 · Waiting on you: M12, S1 · Milestone: report</sub>

- [ ] **M12 · Slides: experiments and statistics** (2 h) ⛔

  Your part of the presentation.

  1. 2–3 slides: the (b) vs (c) figure, feature importance, one ablation takeaway.

  ✅ **Done when:** Slides are in the deck and rehearsed once within the time allotted.

  <sub>Owner: MAT · Wait for: M11 · Waiting on you: N12 · Milestone: presentation</sub>

## 5. Neurophysiology and literature — NUR (30 h)

**Your job:** You provide the brain science: what is already known, what the results may mean and where they are weak. No programming needed.  
**You hand over:** Zotero library, participant table, expectation table, introduction, discussion.  
**You present:** the background, interpretation and limitations.

- [ ] **N1 · Zotero library and verification rule** (2 h) ⛔

  Set up where all references live. The course checks that references are real and say what you claim.

  1. Create a Zotero group and add everyone.
  2. Write the checking rule on one page. Never add a reference suggested by an AI tool without opening the paper.

  ✅ **Done when:** Group library all five can edit; written rule: DOI resolves, authors and year match, each cited claim checked in the full text.

  <sub>Owner: NUR · Wait for: S0 · Waiting on you: D10, E10, F11, M11, N2, N3, N4 · Milestone: baseline</sub>

- [ ] **N2 · Literature: auditory processing, air vs bone conduction** (3 h)

  Learn and summarise how the brain hears, and how bone conduction differs from normal (air) hearing.

  1. Search PubMed and Google Scholar (e.g. 'bone conduction EEG', 'auditory cortex alpha oscillations').
  2. For each paper note: what they found, how many people, how measured, any weakness.

  ✅ **Done when:** At least 6 verified papers, each with a note on finding, method and limits.

  <sub>Owner: NUR · Wait for: N1 · Waiting on you: N5, N7 · Milestone: baseline</sub>

- [ ] **N3 · Literature: EEG of music and native vs foreign language** (3 h)

  Same, for music and language: what changes in EEG when people listen to music, or to their own vs a foreign language.

  1. Search terms such as 'music listening EEG power', 'native language processing EEG', 'relaxing music alpha'.
  2. Prefer reviews first, then single studies.

  ✅ **Done when:** At least 8 verified papers with the same notes.

  <sub>Owner: NUR · Wait for: N1 · Waiting on you: N5, N7 · Milestone: baseline</sub>

- [ ] **N4 · Literature: low-density EEG and prior work on this dataset** (2 h)

  Find out what a 4-electrode system can show, and what others did with this same dataset.

  1. Search the dataset name and 'low-density EEG'.
  2. For each study, check whether the same person appeared in both training and testing. If so, its scores are not comparable with ours.

  ✅ **Done when:** At least 4 verified papers, noting for each whether train/test splits were by subject.

  <sub>Owner: NUR · Wait for: N1 · Waiting on you: N7 · Milestone: full pipeline</sub>

- [ ] **N5 · Expectations table, written before results** (2 h) ⛔

  Write down what you **expect** to see before anyone looks at which features matter. This keeps the interpretation honest.

  1. A table: rhythm × electrode × comparison → expected higher, lower or unknown.
  2. Use BME's feature list (F1) for the names.

  ✅ **Done when:** Band x channel x contrast, each row with a reference or 'no prior evidence'; committed before F9 and M7 run.

  <sub>Owner: NUR · Wait for: N2, N3, F1 · Waiting on you: F9, M7, N8 · Milestone: full pipeline</sub>

- [ ] **N6 · Participants, protocol and confounds** (3 h)

  Describe the 20 participants and what could mislead the results. Excel is enough.

  1. Table of age, gender, mother language, smoking, alcohol, medication, fluency comments.
  2. List the confounds: fixed task order, different songs for different languages, only 3 fluency comments.

  ✅ **Done when:** Participant table matches `Subjects.csv` (n = 20); each confound (task order, song language, fluency comments, medication, smoking, alcohol) is tied to the problems it affects.

  <sub>Owner: NUR · Wait for: S0 · Waiting on you: N9, N10 · Milestone: full pipeline</sub>

- [ ] **N7 · Report section: introduction** (3 h) ⛔

  Write the introduction: why this question matters and what is already known.

  1. From the general (hearing, EEG) to the specific (our three questions).
  2. Every factual sentence points to a checked reference. No filler.

  ✅ **Done when:** In the shared draft; every claim has a verified reference.

  <sub>Owner: NUR · Wait for: N2, N3, N4 · Waiting on you: N11, S1 · Milestone: report</sub>

- [ ] **N8 · Interpretation of the top features** (3 h)

  Explain what the important features might mean in the brain.

  1. Take the top features from M7 and F9 and compare them with your expectation table.
  2. For each, consider the simpler explanation: muscle, eye movement, tiredness.
  3. If nothing beats chance, the interpretation is that, and why it might be so.

  ✅ **Done when:** For each problem's top features: agrees with the expectation table or not, reference, and the artefact explanation (muscle, eye, drift) considered. Says so plainly where nothing is above chance.

  <sub>Owner: NUR · Wait for: N5, M7, F9 · Waiting on you: N9 · Milestone: results</sub>

- [ ] **N9 · Report section: discussion and limitations** (3 h) ⛔

  Write what the results mean and how far they can be trusted.

  1. Compare with the literature.
  2. Limitations: 4 electrodes, 20 subjects, fixed order, song differences, no source localisation.

  ✅ **Done when:** In the shared draft; covers 4 electrodes, 20 subjects, fixed task order and song-language confounds.

  <sub>Owner: NUR · Wait for: N6, N8, M8, M9, E7 · Waiting on you: N11, S1 · Milestone: report</sub>

- [ ] **N10 · Figure: electrode montage and protocol timeline** (2 h) ⛔

  A picture that explains the experiment at a glance.

  1. Head with the 4 electrodes and the ear reference.
  2. Timeline of the conditions in the order they were recorded. PowerPoint or draw.io is fine; use MAT's colours.

  ✅ **Done when:** One figure showing T7, F8, Cz, P4, reference and the order of conditions.

  <sub>Owner: NUR · Wait for: N6, M1 · Waiting on you: M10, N11 · Milestone: results</sub>

- [ ] **N11 · Slides: background, interpretation, limitations** (2 h)

  Your part of the presentation.

  1. 3–4 slides: background and question, what the features suggest, limitations.

  ✅ **Done when:** Slides are in the deck and rehearsed once within the time allotted.

  <sub>Owner: NUR · Wait for: N7, N9, N10 · Waiting on you: N12 · Milestone: presentation</sub>

- [ ] **N12 · Assemble the slide deck** (2 h) ⛔

  Join everyone's slides into one talk that flows.

  1. One template, consistent titles, no repeated explanations.
  2. Add a slide or footer showing who did what. Time a run-through.

  ✅ **Done when:** One deck, one template, each member's contribution named, total length within the limit.

  <sub>Owner: NUR · Wait for: D12, E12, F12, M12, N11 · Waiting on you: S3 · Milestone: presentation</sub>

## Shared: finish

- [ ] **S1 · Report assembly** (2 h each)

  Put all sections into the course template as one report.

  1. Each member pastes their own section and checks their figures.
  2. Write the abstract and conclusion together.

  ✅ **Done when:** All sections are in the official template, abstract and conclusion written, numbers match `results/`, references exported from Zotero.

  <sub>Owner: all five · Wait for: D10, E8, E10, E11, F11, M11, N7, N9 · Waiting on you: S2 · Milestone: report</sub>

- [ ] **S2 · Read-through for generic and filler text** (2 h each)

  Remove vague or repetitive text; the course lowers the grade for it. Then submit.

  1. Swap sections and read someone else's.
  2. Delete sentences that would fit any project. Check numbers against `results/`.

  ✅ **Done when:** Each section is read by someone who did not write it; every claim has a number, figure or checked reference; a non-author has run the Colab notebook. Then send report and code (due 3 business days before presenting).

  <sub>Owner: all five · Wait for: S1, D11 · Waiting on you: S3 · Milestone: report</sub>

- [ ] **S3 · Rehearsal** (2 h each)

  Practise the talk and the questions.

  1. Each member presents their own slides.
  2. Others ask what a lecturer might ask, such as 'why split by subject?'.

  ✅ **Done when:** Two full run-throughs; each member presents their part and answers two questions on it.

  <sub>Owner: all five · Wait for: N12, S2 · Waiting on you: nobody · Milestone: presentation</sub>
