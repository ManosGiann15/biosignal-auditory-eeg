# Features

## 1. Choice of features

From every 4 s window of the four channels (T7, F8, Cz, P4; 200 Hz) we compute 170 features in nine families (Table 1). The set has to work with only four electrodes. A dense montage would allow topographies, spatial filters or source estimates; four channels allow none of these. We therefore describe each channel with a few well-known measures and each of the six channel pairs with three connectivity measures. The channels cover the left temporal (T7), right frontal (F8), central (Cz) and right parietal (P4) scalp, so both the auditory-cortex region and distant sites are represented.

The families answer different questions:

- **Spectral power** (`abspower`, `relpower`) shows how much activity there is in the classical bands delta (1–4 Hz), theta (4–8), alpha (8–13), beta (13–30) and gamma (30–45). Absolute power depends on amplitude and electrode contact, so it is also given relative to the total power at 1–45 Hz, which does not.
- **Spectral shape** (`ratio`, `entropy`) summarises the balance between bands (theta/beta, theta/alpha, alpha/beta) and how evenly power is spread over frequencies, in one number per channel.
- **Time-domain** features (`hjorth`, `stats`) need no spectral estimate. They describe amplitude, mean frequency and signal complexity (Hjorth [1]) and the shape of the amplitude distribution. They are also sensitive to artefacts, which the sanity check uses (Section 3).
- **Connectivity** (`coh`, `plv`, `wpli`) describes the relation between two channels in each band. Coherence and PLV can be raised by a common source or volume conduction between nearby electrodes [3,4]. wPLI is added because it ignores zero-lag coupling [3], at the price of a noisier estimate.

The frequency range 1–45 Hz follows the preprocessing (band-pass 1–45 Hz, 50 Hz notch). A 4 s window gives a spectral resolution of 0.25 Hz and contains at least four cycles of the slowest rhythm (1 Hz). Window overlap is 50 %, so a 120 s recording gives 59 windows. The table has 14 134 rows (240 recordings, `s06_ex10` excluded, see the data section).

Feature names are `family__location__detail`, e.g. `relpower__Cz__alpha`, `coh__T7-F8__beta`.

## 2. Feature table

**Table 1. Features.** x = one channel window, fs = 200 Hz. "Band" is one of delta, theta, alpha, beta, gamma. Channel pairs: T7-F8, T7-Cz, T7-P4, F8-Cz, F8-P4, Cz-P4.

| Family | Formula | Settings | Count |
|---|---|---|---:|
| `abspower` | log10(∫ PSD(f) df) over the band | PSD: one Hann-windowed periodogram of the whole window (Welch [2] with a single segment), mean removed, 0.25 Hz resolution; band edges by linear interpolation, trapezoid rule; floor 1e-30 | 20 |
| `relpower` | band power / power in 1–45 Hz | same PSD | 20 |
| `ratio` | theta/beta, theta/alpha, alpha/beta (linear band powers) | same PSD; trapezoid over the PSD bins within the band; 0 if both powers are 0 | 12 |
| `entropy` | −Σ pₖ ln pₖ / ln N, pₖ = PSD(k) / Σ PSD | bins from 1 to 45 Hz, N = number of bins; value between 0 and 1 | 4 |
| `hjorth` | activity = var(x); mobility = √(var(x′) / var(x)); complexity = mobility(x′) / mobility(x) | x′ = difference of consecutive samples; population variance | 12 |
| `stats` | standard deviation; skewness = E[(x−μ)³]/σ³; excess kurtosis = E[(x−μ)⁴]/σ⁴ − 3 | population σ (ddof = 0); Gaussian gives 0 for both skewness and excess kurtosis | 12 |
| `coh` | mean over the bins of the band of \|Sxy\|² / (Sxx Syy) | 1 s Hann segments, 50 % overlap (7 segments per window); bins with low ≤ f < high | 30 |
| `plv` | \|mean over time of exp(i (φx − φy))\| | zero-phase Butterworth band-pass of order 4 (`sosfiltfilt`) per band; φ = Hilbert phase | 30 |
| `wpli` | \|Σf \|E[Im Sxy]\|\| / Σf E[\|Im Sxy\|] over the bins of the band, E = mean over segments | same segments as coherence, mean removed per segment, Hann window; bins with low ≤ f < high; after [3] | 30 |
| **Total** | | | **170** |

Bands are those of `configs/default.yaml`. A band edge is never counted twice: coherence and wPLI use bins with low ≤ f < high, and adjacent bands for the power features share only their common edge frequency. A channel that is flat in a window gets 0 for all features, so the table has no NaN or infinite values. The table is built by `python -m src.features.build`, which checks the number of columns, missing values and the range of each family. Each family was also checked with synthetic signals (for example, a 10 Hz sine has relative alpha power 1 and Hjorth mobility 2·sin(π·10/200); Gaussian noise has skewness and excess kurtosis near 0).

## 3. Sanity check on the real data

Before any statistics we checked the features against what is known about the EEG (`docs/F8_sanity_check.md`).

- **Alpha with eyes closed.** Relative alpha power was higher with eyes closed than with eyes open in 15–18 of 20 subjects, depending on the channel and on absolute or relative power. The median ratio of closed to open alpha power was 1.35–1.78 and was largest at Cz and P4.
- **Muscle and eye artefacts.** Relative gamma was higher at T7 and F8 than at Cz and P4 in 18 of 20 subjects, as expected for muscle activity from nearby scalp and jaw muscles. At F8, 9.8 % of the eyes-open windows had an excess kurtosis above 5 (1.0 % with eyes closed), which fits blinks and eye movements. No windows were removed. Features in the gamma band at T7 and F8 and kurtosis at F8 need careful interpretation.
- **Bone conduction device.** Spectra of bone-conduction and in-ear recordings (up to 100 Hz) differ by at most 0.26 dB in every channel and band, and the sign differs between subjects. We found no interference specific to the bone-conduction device. A 50 Hz mains peak and a small peak near 66.7 Hz (cause unknown) occur with both methods and lie above the 45 Hz cut-off.

Limits: bone conduction was always recorded after in-ear, so conduction method is confounded with time; at 200 Hz interference above 100 Hz cannot be seen; and the thresholds for muscle and kurtosis are practical choices, not validated detectors.

## 4. Per-feature statistics

To see which features differ between conditions without a classifier, we tested every feature separately (`src/stats/feature_stats.py`, following the analysis plan). The same recordings and the same rest normalisation (each subject's features standardised with that subject's own rest recordings) are used as in the classification. All windows of a subject are first averaged, so there is one value per subject and condition and windows from the same person are never treated as independent.

- (a) in-ear versus bone conduction (music averaged): Wilcoxon signed-rank test, 20 subjects.
- (b) native, non-native and neutral music, in-ear: Friedman test, 20 subjects.
- (c) the same three music types, bone conduction: Friedman test, 19 subjects (`s06_ex10` excluded).

The p-values of the 170 features were corrected within each comparison with the Benjamini–Hochberg false discovery rate (q < 0.05). Pairwise Wilcoxon tests with Holm correction were planned for features that pass. Effect sizes are the matched-pairs rank-biserial correlation (a) and Kendall's W (b, c).

**Result.** No feature was significant after correction in any of the three comparisons. The smallest q-values were 0.91 (a), 0.90 (b) and 0.75 (c). The smallest uncorrected p-values were between 0.004 and 0.03 (for example absolute alpha power at Cz in (c), p = 0.0044). With 170 tests, about 8 features are expected to reach p < 0.05 by chance, so these cannot be called differences. Because no feature passed, no pairwise test was needed. The effect sizes were small to moderate.

This does not show that the conditions are the same. With 20 subjects only large effects can be detected reliably, and every feature is tested on its own. Whether the features carry information together is a question for the classifiers (see the classification sections).

## 5. Figures

Figure 1 shows relative band power for each band, channel and experiment, with one dot for each subject. Figure 2 shows the wPLI between the four channels for each band and condition. Coherence and PLV matrices have the same layout (`docs/figures/connectivity_coh.png`, `connectivity_plv.png`); absolute power is in `band_abspower.png`. The figures show raw feature values, not rest-normalised ones, so that they can be read in physical units.

![Figure 1. Relative band power per channel (columns) and band (rows). Boxes: median and quartiles over subjects; dots: single subjects. Rest in grey, in-ear music with solid fill, bone-conduction music hatched.](figures/band_relpower.png)

![Figure 2. wPLI between channel pairs, mean over subjects, for each band (rows) and condition (columns). Music conditions combine in-ear and bone conduction. The colour scale is the same in each row only.](figures/connectivity_wpli.png)

What the figures show: the differences between music types are small compared with the spread between subjects, which agrees with the statistics. The clearest effects are between rest and listening (Figure 1): relative alpha is higher during music than with eyes open at rest in all channels (eyes closed lies in between), and relative delta is higher at rest than during music in all channels. wPLI is between 0.43 and 0.58 in every band and condition, and highest in alpha. Such values for unrelated brain regions are expected from the bias of the estimate with few segments [3]; they should be compared between conditions, not read as strong coupling.

## 6. Limitations

- Four electrodes: no spatial resolution, and connectivity between neighbouring or reference-sharing channels can reflect volume conduction.
- Short windows: wPLI uses 7 overlapping segments of 1 s, and the PLV filter acts inside each 4 s window, so the delta band (1–4 Hz) can be affected by edge effects.
- 50 % overlap makes neighbouring windows dependent. This is why the statistics use subject means.
- Gamma and part of beta at T7 and F8 can contain muscle activity; F8 also picks up eye movements.
- Hjorth activity and kurtosis are dominated by artefacts in a few windows (activity up to 25 262 µV²), and we did not remove windows.

## References

1. Hjorth B. EEG analysis based on time domain properties. *Electroencephalography and Clinical Neurophysiology* 1970; 29(3): 306–310. doi:10.1016/0013-4694(70)90143-4
2. Welch PD. The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. *IEEE Transactions on Audio and Electroacoustics* 1967; 15(2): 70–73. doi:10.1109/TAU.1967.1161901
3. Vinck M, Oostenveld R, van Wingerden M, Battaglia F, Pennartz CMA. An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. *NeuroImage* 2011; 55(4): 1548–1565. doi:10.1016/j.neuroimage.2011.01.055
4. Lachaux JP, Rodriguez E, Martinerie J, Varela FJ. Measuring phase synchrony in brain signals. *Human Brain Mapping* 1999; 8(4): 194–208. doi:10.1002/(SICI)1097-0193(1999)8:4<194::AID-HBM4>3.0.CO;2-C

*Reference check (N1 rule): title, authors, year, volume, pages and DOI of all four were found in PubMed, Crossref-based or publisher records. The claims in the text were not yet checked against the full texts. This must be done before the references go into the Zotero group.*
