# Statistical Analysis Plan

## 1. Purpose and conventions

This document defines how the results of the Biosignal project will be
judged. It is written before any real classification result is seen,
so that no test, setting or classifier is chosen after looking at the
scores.

Status: approved by Manos (CS-2) on 2026-12-14, all sections.
Owner: MAT. Approved by the team on: ____

### Default settings

All main results use the following settings, taken from
`configs/default.yaml` and the S0 decisions in `INTERFACES.md`:

- Window duration: 4 seconds.
- Window overlap: 50%.
- Recordings capped at 120 seconds.
- Rest normalisation: on.
- EMD: off.
- Feature set: `all` (170 features).
- Classifiers: logistic regression, LDA, SVM-RBF, random forest, KNN.
- Outer cross-validation: leave one subject out (20 folds).
- Random seed: 42.

### Significance conventions

- Significance level: α = 0.05.
- All tests are two-sided, except the permutation test against chance
  (Section 3), which is one-sided: only scoring above chance counts.
- Every p-value is reported together with an effect size.
- Corrected p-values (or q-values) are reported next to the uncorrected ones.

### Problems and chance levels

| Problem | Data | Classes | Chance level |
|---|---|---|---:|
| `a` | ex05–ex10 | in-ear, bone | 50% |
| `b` | ex05–ex07 | native, non-native, neutral | 33% |
| `c` | ex08–ex10 | native, non-native, neutral | 33% |
| `control` | ex01, ex02 | eyes open, eyes closed | 50% |
| `drift` | ex01, sessions 1 and 3 | session 1, session 3 | 50% |

---

## 2. Main comparison: (b) vs (c)

### 2.1 Paired comparison of music-type accuracy (M3, M9)

**Question**

Does the conduction method change how well music types can be told
apart?

**Data**

For each subject, the window-level accuracy on that subject when it is
held out, in problem (b) and in problem (c). This gives 20 pairs per
classifier. Window level was fixed in S0 (decision 3): at recording
level a subject can only score 0, 1/3, 2/3 or 1, which is too coarse.
Recording-level accuracy is reported but not tested.

**Test**

Wilcoxon signed-rank test on the paired differences
(accuracy in (c) − accuracy in (b)), one test per classifier.

**Correction**

Holm correction across the five classifiers.

**Effect size**

- Matched-pairs rank-biserial correlation (from −1 to +1).
- Mean difference in accuracy with a 95% bootstrap confidence interval
  (10,000 resamples of subjects, seed 42).

**Interpretation rule**

If neither (b) nor (c) is above chance (Section 3), the comparison
cannot tell much, whatever its p-value, and this is stated.

**Caveats**

- Conduction is confounded with time: ex05–ex07 always came before
  ex08–ex10. A difference cannot be attributed to conduction alone
  (see Section 6).
- With 20 subjects, only large differences can be detected.

**Number of tests:** 5 (one per classifier).

---

## 3. Classification versus chance

### 3.1 Within-subject permutation test (E6, E7)

**Question**

Is each classifier better than guessing?

**Statistic**

Mean accuracy across held-out subjects, at window level. Recording
level is also reported.

**Procedure**

- Labels of whole recordings are shuffled within each subject.
  Windows never move on their own.
- The whole cross-validation is repeated on the shuffled labels.
- Number of permutations: 500 (`permutation.n`).
- p = (1 + number of shuffles scoring at least as high as the real
  score) / (1 + number of shuffles).

**Correction**

- Holm correction across the 15 main results
  (5 classifiers × problems (a), (b), (c)).
- The `control` problem is not corrected: it only checks that the code
  works.
- The `drift` problem is corrected separately (Section 6).

**Reported for every result**

Accuracy, sensitivity, specificity and F1 (macro one-vs-rest for three
classes), as mean ± SD across subjects, with the chance level and the
corrected p-value.

**Caveats**

- With 500 permutations the smallest possible p is 1/501 ≈ 0.002.
  This is below the strictest Holm threshold for 15 tests
  (0.05 / 15 ≈ 0.0033), so a significant result is possible.
- Fewer permutations would make significance impossible after
  correction.

**Number of tests:** 15 main + 5 `drift`.

---

## 4. Per-feature statistics

These tests use no classifier. They show which features differ
between conditions (F9).

**Unit of analysis (all problems)**

One value per subject per condition: the mean of that subject's
windows, using rest-normalised features (S0 decision 2).

### 4.1 Problem (a): in-ear vs bone

**Data**

For each subject: in-ear = mean over ex05–ex07,
bone = mean over ex08–ex10.

**Test**

Wilcoxon signed-rank test, one per feature.

**Correction**

Benjamini–Hochberg false discovery rate (FDR) across all features;
significant if q < 0.05.

**Effect size**

Matched-pairs rank-biserial correlation.

**Number of tests:** 170.

### 4.2 Problems (b) and (c): music types

**Data**

For each subject: one value for native, non-native and neutral music,
separately for in-ear (b) and bone (c).

**Test**

Friedman test across the three music types, one per feature.
For features with q < 0.05: pairwise Wilcoxon signed-rank tests
between the three music types, Holm-corrected within that feature.

**Correction**

Benjamini–Hochberg FDR across all features, separately for (b) and
(c); significant if q < 0.05.

**Effect size**

- Friedman: Kendall's W (from 0 to 1).
- Pairwise tests: matched-pairs rank-biserial correlation.

**Number of tests:** 170 for (b) + 170 for (c), plus pairwise tests.

**Caveats (Section 4)**

- Many features are strongly correlated (for example absolute and
  relative power in the same band), so significant features are not
  independent findings.
- A significant difference does not mean the feature is useful for
  classification, and the reverse.

---

## 5. Ablations

Ablations change one setting at a time. All other settings stay at the
defaults of Section 1. They are run on all three problems with all
five classifiers.

### 5.1 Window length and overlap (M5)

**Values**

Window length 2, 4 and 8 s × overlap 0% and 50% (6 settings).

**Compared at**

Recording level, because the number of windows differs between
settings.

### 5.2 EMD and rest normalisation (M6)

**Values**

- EMD: off, on.
- Rest normalisation: on, off.

**Compared at**

Window and recording level. Paired per-subject differences with the
Wilcoxon signed-rank test and the rank-biserial correlation.

**Caveats (Section 5)**

- Ablations are exploratory and descriptive. They are not corrected
  for multiple comparisons, and this is stated.
- Ablation results are **not** used to choose the settings of the main
  results, which stay at the defaults.

---

## 6. Time-order control (M8)

**Question**

Can time alone (fatigue, drowsiness, electrode drift) be detected in
the EEG?

**Procedure**

Classify rest session 1 vs rest session 3 (`drift` problem) with the
same pipeline, the five classifiers and the permutation test of
Section 3. Holm correction across the five classifiers.

**Interpretation**

- Above chance: time alone changes the EEG enough to be detected, so
  condition differences may partly reflect time.
- At chance: this does not rule out the confound. It only shows that
  this check did not detect it.

**Number of tests:** 5.

---

## 7. Test summary

| Analysis | Test | Correction | Effect size | Tests |
|---|---|---|---|---:|
| (b) vs (c) | Wilcoxon signed-rank | Holm, 5 classifiers | rank-biserial, bootstrap CI | 5 |
| Above chance | Permutation (500), one-sided | Holm, 15 results | — | 15 |
| Feature differences (a) | Wilcoxon signed-rank | FDR | rank-biserial | 170 |
| Feature differences (b), (c) | Friedman + pairwise Wilcoxon | FDR, Holm within feature | Kendall's W, rank-biserial | 340 + pairwise |
| Ablations | Wilcoxon signed-rank | none (exploratory) | rank-biserial | — |
| Time-order control | Permutation (500), one-sided | Holm, 5 classifiers | — | 5 |

---

## 8. General analysis rules

1. Every split is by subject. No subject appears in both training and
   test data.
2. All five classifiers are always reported. If one is called "best",
   it is stated that it was chosen after seeing the scores.
3. Main results always use the default settings of Section 1.
4. Every p-value is reported with its effect size and correction.
5. Results that are not better than chance are reported as such.
6. Random seeds are fixed (42) so that every result can be reproduced.
7. The plan is approved by the team before E5 produces real results.
8. Any later change is recorded in Section 10.

---

## 9. Choices requiring team confirmation

| Choice | Proposed convention to confirm |
|---|---|
| Correction for (b) vs (c) | Holm across the 5 classifiers |
| Correction for permutation tests | Holm across all 15 main results (not per problem) |
| Number of permutations | 500, if runtime allows (CS-2) |
| Feature-level correction | Benjamini–Hochberg FDR, per problem (BME) |
| Bootstrap resamples | 10,000 |
| Ablations | Exploratory, not corrected |

---

## 10. Change log

| Date | What changed | Why | Results seen? |
|---|---|---|---|
| 2026-12-14 | KNN added as a fifth classifier. Holm: 15 results against chance (was 12), 5 for (b) vs (c) and for drift (were 4). | Suggested by the supervising professor. | Only the E4 baseline (logistic regression, `control` and (a)). No KNN result. |
| 2026-12-14 | Stated that the permutation test is one-sided. | The text said all tests are two-sided; the E6 code was already one-sided. | Same as above. |
| 2026-12-14 | `s06_ex10` is left out of every result. (c) and (b) vs (c) therefore use 19 subjects: subject 6 has no neutral bone recording. (a) and (b) keep 20. | `s06_ex10` is an exact copy of `s05_ex10` in the published dataset. | Only the E4 baseline (it showed (a) with and without the copy). Nothing on (b) or (c). |
| 2026-12-14 | E5 run before the team approved this plan. | Decided by CS-2. | Same as above. |
| 2026-12-22 | Permutation tests (E7) may stop early: once 50 shuffles score at least as high as the real window-level score, checked in the order the shuffles were drawn, the result stops and p = 50 / shuffles run. Such a p is always 0.10 or more. All other results get the full 500 shuffles and the formula of Section 3. For stopped results the recording-level p-value is approximate. Holm correction is unchanged. | 500 shuffles for all 20 results would take about 20 days on one computer. Decided by CS-2. | Yes: the E5 accuracies on (a), (b) and (c). No p-value had been seen for any of these 20 results. p-values from an exploratory search with other models, outside this plan, had been seen for (a), (b), (c) and `drift`. |
| 2026-12-23 | Window ablation w2_o50 (2 s, 50% overlap) was not run; M5 reports the other five window settings. | With the SVM it took more than 10 hours for one problem without finishing; the other settings already showed no effect of window length. Team decision: keep the current plan. | Yes: all 30 results of default and w2_o0 and the window-level results of w4_o0, w8_o0 and w8_o50. |