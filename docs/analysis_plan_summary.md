# Statistical Analysis Plan — Summary

## Purpose
This plan fixes, **before any real result is seen**, how the results are evaluated, so that no test, setting or
classifier is chosen after looking at the scores. Full procedures and caveats: [`analysis_plan.md`](analysis_plan.md).

## Data and problems
PhysioNet auditory EEG dataset: 20 subjects, 4 channels (T7, F8, Cz, P4), 200 Hz.

| Problem | Classes | Recordings | Chance |
|---|---|---|---:|
| (a) | in-ear vs bone conduction | ex05–07 vs ex08–10 | 50% |
| (b) | native vs non-native vs neutral music, in-ear | ex05–07 | 33% |
| (c) | native vs non-native vs neutral music, bone conduction | ex08–10 | 33% |
| Control | eyes open vs eyes closed (positive control) | ex01, ex02 | 50% |
| Drift | rest session 1 vs session 3 (time-order check) | ex01 | 50% |

## Default settings (all main results)
- Recordings capped at 120 s; 4 s windows with 50% overlap.
- Per-subject normalisation to the subject's own resting EEG (uses no class labels).
- All 170 features (spectral, statistical, Hjorth, connectivity); EMD off.
- Five classifiers, all reported: logistic regression, LDA, SVM-RBF, random forest, KNN.
- Random seed 42; α = 0.05; two-sided tests, except the one-sided permutation test against chance.

## Evaluation
- **Leave-one-subject-out** cross-validation (20 folds): the test subject is never seen during training.
- Scaling, feature selection and hyperparameter tuning are fitted **inside each training fold** (nested CV),
  so no information from the test subject leaks into training.
- Metrics: accuracy, sensitivity, specificity, F1 (macro one-vs-rest for three classes), as mean ± SD across subjects.
- Evaluated at **window level** and at **recording level** (majority vote over a recording's windows).

## Statistical analyses

| # | Question | Test | Correction | Effect size |
|---|---|---|---|---|
| 1 | Is each classifier better than chance? | Permutation test: 500 shuffles of whole-recording labels within subject | Holm, 15 results (5 classifiers × 3 problems) | — |
| 2 | Does conduction change music-type discriminability? ((b) vs (c)) | Wilcoxon signed-rank on per-subject window-level accuracy (20 pairs), per classifier | Holm, 5 classifiers | Rank-biserial correlation; mean difference with 95% bootstrap CI |
| 3a | Which features differ between in-ear and bone? | Wilcoxon signed-rank on per-subject means | Benjamini–Hochberg FDR, 170 features | Rank-biserial correlation |
| 3b | Which features differ between music types, (b) and (c)? | Friedman test; pairwise Wilcoxon for significant features | FDR across features; Holm within feature | Kendall's W; rank-biserial correlation |
| 4 | Is time alone detectable? (drift) | Permutation test, same pipeline | Holm, 5 classifiers | — |

**Interpretation rules**
- If (b) and (c) are both at chance, analysis 2 is reported as uninformative.
- A non-significant drift result does not rule out a time confound.

## Ablations (exploratory)
One setting changes at a time, on all problems and classifiers. Compared with paired Wilcoxon tests per subject,
not corrected for multiple comparisons, and **never used to select the settings of the main results**.

| Setting | Values | Compared at |
|---|---|---|
| Window length × overlap | 2, 4, 8 s × 0%, 50% | recording level |
| EMD | off, on | window and recording level |
| Rest normalisation | on, off | window and recording level |

## Known limitations
- **Task order was identical for all subjects** (in-ear before bone), so conduction is confounded with time
  (fatigue, drowsiness, electrode drift). The drift check tests for this but cannot remove it.
- 20 subjects: only large effects can be detected.
- 4 electrodes: limited spatial information.
- Many features are correlated, so significant features are not independent findings.

## Changes
Any change after approval is recorded, with date and reason, in the change log of `analysis_plan.md`.