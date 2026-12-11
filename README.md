# OPS-SAT-AD: difference-domain variability and estimator dependence of onset-centred analyses

This repository contains the code, intermediate files and reference values for a set of analyses of the OPS-SAT-AD satellite telemetry benchmark. The analyses examine (i) segment-level separation of anomalous and nominal telemetry using first- and second-difference features under length control, and (ii) onset-centred statistics together with their dependence on the change-point estimator, including position-adjusted pseudo-onset controls.

## Status and scope

- **All analyses are exploratory.** The analysis plan (hypotheses H1-H5 and parameters, `docs/analysis_plan_freeze.json`) was recorded on 14 October 2026, after extensive exploratory work. It is provided with its commit history for transparency and documents the parameters used; it is not a pre-registration. The file is not modified in later releases.
- The earlier implementation (placebo contrast, sixteen-model attribution, Kendall's W) is preserved in `legacy_v1/` for reference. The current pipeline extends it with length-matched segment-level analysis and estimator-aware controls, and supersedes it.
- Two interpretations from the earlier implementation were refined once estimator-aware controls were applied: (i) that rate-of-change variance marks anomaly onset, and (ii) that sixteen models never rely on level. The current analysis instead reports a length-controlled segment-level result and an estimator-aware analysis of onset-centred statistics.
- One interpretation of the first revision was withdrawn in the second revision: that the signal is carried by extended intervals rather than by a localised onset. With primary-estimator onsets on a fixed sample, short windows and the remainder of the segment discriminated about equally well; short-window discrimination therefore depends on the onset estimator (see "Summary of results").
- The study covers one CubeSat. Early detection and operator utility are not evaluated and are directions for follow-up work.

## Releases

| Tag | Content |
|---|---|
| `v1-original-submission` | Original submission code |
| `v2.0.0-revision` | First-round revision (length-matched segment level, estimator-aware controls, injection) |
| `v1.0-review` | Second-round revision (tag cited in the manuscript) (see `CHANGELOG.md`): 2,000-resample bootstrap, fixed-sample and channel-level window scans, position-adjusted pseudo-onset comparison, matching sensitivity, independence checks, difference-domain injection |

Commits after the `v1.0-review` tag change documentation only unless a later tag states otherwise.

## Summary of results

- **Segment level.** After one-to-one length matching, first- and second-difference features separate anomalous from nominal segments in four of six analysable channels (CADC0872, 0873, 0874, 0888; length-matched AUC 0.95-0.99), where length and sampling interval alone gave AUC 0.47-0.59 in the analysed matching draw. The result was stable across 30 redrawn matchings and calliper matching (the covariate-only random-forest AUC in CADC0888 ranges 0.51-0.71 over redraws, so that channel-model pair is a boundary case), across temporal-cluster cross-validation in the two channels with many clusters, and on the benchmark's official train/test split (derivative-set test AUC 0.96-1.00). Matching was on length only; the share of 5 s segments remains unbalanced in some channels, so sampling interval is a covariate, not a controlled factor.
- **Increment over distributed features.** The gain of our derivative set over the four derivative features distributed with the benchmark is small and channel-dependent: +0.016 to +0.064 AUC in the four conclusive channels, with the 95% interval excluding zero in 5 of 8 model-channel pairs (2,000 resamples).
- **Recorded hypothesis H1.** Difference features exceeding level features in at least five of six channels was **not met**: four of six channels for both models, with and without length matching (CADC0892, random forest, unmatched: +0.046 [-0.001, 0.108]). The four-channel pattern is a post hoc observation.
- **Inconclusive channels.** CADC0892 remains partly confounded with length under quartile matching (covariate-only AUC 0.74-0.81) and shows no detectable advantage of difference features under calliper matching (derivative-minus-level +0.03 to +0.05, lower bounds below zero; at most 34 pairs). CADC0894 has 21 anomalous segments and wide intervals.
- **Onset-centred contrasts.** Around estimated onsets, variance contrasts against random pivots are large (probability of superiority A = 0.76-0.98) and are conditional on the change-point estimator. After position adjustment, no estimator favoured true onsets for the first difference in CADC0888; CUSUM favoured true onsets in CADC0872-0874 (specific to that estimator, not length-matched). An onset-specific signature is not established.
- **Window scan.** With primary-estimator onsets on a fixed sample (177 onsets, 1,000 random-pivot negatives per seed), AUC was 0.95-0.99 in every window from +/-8 ticks to the remainder of the segment; channel-level scans agree. Scans with PELT and CUSUM onsets (different samples) gave 0.59-0.77 in short windows. Short-window discrimination therefore depends on the onset estimator; the temporal extent of the discriminative information is an open question.
- **Injection.** The pipeline detects injected variance increases, including increases concentrated in the difference domain (level variance still rose modestly, so it is described as only approximately constant; the x5 condition is excluded from interpretation). PELT and CUSUM recovered injected change points within +/-5 ticks in at most 2.8% of segments.
- **Selection.** Onset-level channels were selected using detector performance with a permissive criterion; CADC0892 (MCC -0.09 [-0.27, 0.05]) was not carried into the onset-centred analysis. The onset sample (177 of 386 eligible anomalous segments) is weighted towards clearer cases.

## Repository layout

```
.
├── README.md
├── CHANGELOG.md                       # per-release changes
├── LICENSE                            # MIT (code)
├── src/common/
│   ├── rev_common.py                  # shared utilities, constants, paths (reads environment variables)
│   ├── rev_seg_common.py              # segment-level helpers: feature loading, matching, out-of-fold models, AUC (second revision)
│   └── rev_win_common.py              # window-scan helpers: raw series, onsets, window statistics (second revision)
├── pipeline/
│   ├── 01_onset_estimation/           # original pipeline incl. KF-BOCPD onset stage (paper2_pipeline.py)
│   ├── 02_segment_level/              # segment-level analysis (primary result)
│   │   ├── rev8_segment_level.py          # first-round CV and bootstrap (writes rev8_segment_level.csv)
│   │   ├── rev8b_segment_level.py         # segment-level AUC differences; --n-boot 2000 for the second revision
│   │   ├── rev8c_rough_ablation.py        # roughness ablation
│   │   ├── rev8_matching_sensitivity.py   # matching redraws and calliper sensitivity (second revision)
│   │   ├── rev13_matching_table.py        # length distributions before/after matching, sampling-interval shares (second revision)
│   │   ├── rev10_adjacency.py             # temporal adjacency and cluster-grouped cross-validation (second revision)
│   │   └── rev18_official_split.py        # official train/test split (second revision)
│   ├── 03_onset_contrasts/            # symmetric statistics, cluster CIs: rev2
│   ├── 04_estimator_controls/         # pseudo-onsets, estimator matrix, synthetic validation, agreement
│   │   ├── rev1, rev3, rev4, rev9_estimator_agreement
│   │   ├── rev16_position_dependence.py   # position dependence of the log variance ratio in nominal segments (second revision)
│   │   └── rev9_position_adjusted.py      # position-adjusted pseudo-onset comparison (second revision)
│   ├── 05_window_power/               # window scans and injection
│   │   ├── rev10_window_scan.py           # PELT and CUSUM window scan
│   │   ├── rev12_window_primary.py        # primary-estimator window scan on a fixed sample (second revision)
│   │   ├── rev17_window_by_channel.py     # channel-level window scan (second revision)
│   │   ├── rev17b_window_by_channel.py    # restartable version of rev17; same output file (second revision)
│   │   ├── rev11_injection.py             # injection analysis
│   │   ├── rev11_repro.py                 # reproduction check of the injection analysis (second revision)
│   │   └── rev14_inject_hf.py             # difference-domain (high-frequency) injection (second revision)
│   ├── 06_sequence_models/            # sequence models (rev6), attribution baselines (rev12); sensitivity analyses
│   ├── 07_supplementary/              # tabular models (rev5), seventeenth model (rev7)
│   ├── 08_figures/                    # number and figure helpers
│   │   ├── make_paper_numbers.py
│   │   ├── make_final_numbers.py          # builds ledger/FINAL_NUMBERS.md (second revision)
│   │   └── rev19_collect.py               # collects second-revision outputs (second revision)
│   └── run_all.sh, run_rev6.sh        # launchers used for the runs (see "Launchers")
├── data/
│   ├── OPSSAT-AD/                     # place dataset.csv and segments.csv here (not committed)
│   └── derived/                       # intermediate files required by the scripts (see below)
├── outputs/
│   ├── tables/                        # result tables (CSV), including second-revision tables
│   ├── figures/                       # Fig5_window_scan.pdf, FigS1_window_scan_PELT_CUSUM.pdf (PNG files are git-ignored)
│   └── logs/                          # run logs
├── ledger/
│   ├── numbers_ledger.csv             # sample-size ledger: every n with its source script
│   └── FINAL_NUMBERS.md               # reference numbers for the second revision
├── docs/analysis_plan_freeze.json     # recorded analysis plan (unchanged)
├── env/requirements.lock.txt          # pinned environment
└── legacy_v1/                         # earlier implementation (superseded, kept for reference)
```

## Data

- **OPS-SAT-AD** (Ruszczak, Kotowski, Evans & Nalepa, *Sci. Data* 12, 710, 2025), Zenodo version v2: <https://doi.org/10.5281/zenodo.15108715> (accessed October 2026).
- Download `dataset.csv` and `segments.csv` into `data/OPSSAT-AD/`. They are not redistributed here; the dataset licence on its Zenodo record applies. Several second-revision scripts (`rev10_adjacency.py`, `rev18_official_split.py`) read `segments.csv` from `OPSSAT_BASE_DIR`; place or link the file there (see "Configuration").
- A *segment* is one labelled interval of one channel (anomalous or normal). A *tick* is a sample position after sorting the segment by timestamp (no resampling; the sampling interval is 1 s or 5 s). Labels delimit a segment but do not give the onset instant; onsets are data-derived estimates. Segments were labelled by operations engineers, so separation may partly reflect annotation criteria.
- Dataset facts used as sanity checks: 434 anomalous and 1,689 normal segments over nine channels. Analysable channels (at least ten segments of each class): CADC0872 (131 anomalous / 415 normal), CADC0873 (105 / 488), CADC0874 (69 / 125), CADC0888 (60 / 192), CADC0892 (34 / 177), CADC0894 (21 / 123). CADC0884 has no anomalous segments; CADC0886 (3 / 8) and CADC0890 (11 / 3) have too few segments of one class for classification.

## Intermediate files (`data/derived/`) and their provenance

The analysis scripts read intermediate files in addition to the raw data. Their provenance is as follows.

| File | Content | Produced by | Read by |
|---|---|---|---|
| `data/derived/p2_segment_features.csv` | per-segment features (level, dispersion, derivative statistics, covariates) | `pipeline/01_onset_estimation/paper2_pipeline.py` | `rev8*`, `rev8c`, `rev8_matching_sensitivity`, `rev13`, `rev10_adjacency`, `rev18` (via `rev_seg_common.py`) |
| `data/derived/rev4_onsets.csv` | onsets (true and pseudo) for PELT(3), PELT(5), CUSUM, level-input BOCPD | `pipeline/04_estimator_controls/rev4_estimator_matrix.py` | `rev5`, `rev6`, `rev9`, `rev10`, `rev12`, `rev9_position_adjusted`, `rev16`, `rev17` |
| `causal_pipeline_outputs/stage2_mc_draws_raw.csv`, `stage2_mc_segment_summary_corrected.csv` (+ `_NORMAL` variants) | KF-BOCPD Monte Carlo onset draws and reliability grades (primary estimator) | Precomputed input from the original pipeline. `legacy_v1/scripts/02_onset_estimation.py` is a reconstruction with assumed grade thresholds and is not guaranteed to reproduce these files | `rev_common.py` (`STAGE`), `rev2`, `rev9`, `rev5`, `rev7`, `rev12_window_primary`, `rev17` |

> **Reproduction scope.** Onset-centred results with the primary estimator depend on the `stage2_*` files, which are provided as fixed inputs; reproduction therefore starts downstream of them. Regenerating the primary-estimator onsets from raw data additionally requires re-running that stage and comparing it with the reference counts below. The channel-screening detector results (MCC by channel) were produced in the original pipeline and are reported in the manuscript and `ledger/FINAL_NUMBERS.md`; they are not regenerated by the scripts in this repository.

## Environment

Python 3.12.3 with NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.14.1 (GPU), XGBoost 3.4.1, LightGBM 4.7.0, ruptures 1.1.10. The full pinned list is in `env/requirements.lock.txt`. Runs used an NVIDIA RTX PRO 6000 Blackwell (driver 580.126.09).

SHAP and Captum are not part of this environment. The SHAP/Captum analyses of the earlier implementation were run in a separate environment and are not used in the main results. Integrated gradients in `rev12` are implemented directly in PyTorch.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r env/requirements.lock.txt   # choose the torch build matching your CUDA
```

## Configuration

Paths are controlled by environment variables (no author-specific paths are hard-coded in the Python code):

```bash
export OPSSAT_BASE_DIR=/path/to/working/dir     # must contain paper2_outputs/ and causal_pipeline_outputs/
                                                # (copy files from data/derived/ there as needed);
                                                # also segments.csv for rev10_adjacency / rev18
export OPSSAT_OUT_DIR=$OPSSAT_BASE_DIR/revision_outputs   # default
```

`rev_common.py` defines `BASE`, `STAGE = BASE/causal_pipeline_outputs`, `OUT`, the channel list `[CADC0872, 0873, 0874, 0888, 0894]` (onset-centred analysis), `BURN_IN = 5` and `MIN_W = 5`. `rev_seg_common.py` (six segment-level channels) and `rev_win_common.py` import it. Each script inserts `src/common` into `sys.path` automatically. New scripts write to `OUT`; output names are listed in the result-to-script map and can overwrite files of the same name in `OUT`, so use a fresh `OPSSAT_OUT_DIR` when comparing a re-run with the reference tables in `outputs/tables/`.

## Running

Smoke tests (minutes) before full runs:

```bash
python pipeline/04_estimator_controls/rev9_estimator_agreement.py
python pipeline/02_segment_level/rev8_segment_level.py --quick
python pipeline/05_window_power/rev10_window_scan.py --quick
python pipeline/05_window_power/rev11_injection.py --quick
```

Full runs, in dependency order (steps 1-10 are the first-round pipeline; steps 11-19 were added in the second revision):

| Step | Command | Approx. runtime* | Output |
|---|---|---|---|
| 1 | `python pipeline/04_estimator_controls/rev4_estimator_matrix.py` | minutes | `rev4_onsets.csv` |
| 2 | `python pipeline/03_onset_contrasts/rev2_symmetric_ci.py` | minutes | `rev2_symmetric_A_ci.csv` |
| 3 | `python pipeline/04_estimator_controls/rev9_estimator_agreement.py` | minutes | `rev9_estimator_agreement.csv` |
| 4 | `python pipeline/02_segment_level/rev8b_segment_level.py` | ~20 min | `rev8b_segment_level.csv` |
| 5 | `python pipeline/02_segment_level/rev8c_rough_ablation.py` | minutes | roughness ablation |
| 6 | `python pipeline/05_window_power/rev10_window_scan.py` | ~15-25 min | `rev10_window_scan.csv` |
| 7 | `python pipeline/05_window_power/rev11_injection.py` | ~10-20 min | `rev11_injection_auc.csv`, `rev11_estimator_recovery.csv` |
| 8 | `python pipeline/06_sequence_models/rev6_seq_models.py --neg random --estimators PELT3 --models CNN1D,TCN,BiLSTM,BiGRU,TinyTransformer --seed 1 --gpu 0 --n-boot 100` (also `--neg pseudo`; seeds 1, 2, 3; seed 42 is the default) | tens of minutes per seed | `rev6_auc*.csv` |
| 9 | `python pipeline/06_sequence_models/rev12_seq_attr.py ...` (same arguments) | ~20-40 min | `rev12_attr_baselines.csv` |
| 10 | `python pipeline/07_supplementary/rev5_models.py`, `rev7_mlp_attrib.py` | minutes | tabular models, seventeenth model |
| 11 | `python pipeline/02_segment_level/rev8b_segment_level.py --n-boot 2000` (copy the result to `rev8b_segment_level_boot2000.csv`; the script writes `rev8b_segment_level.csv`) | longer than step 4 | `rev8b_segment_level_boot2000.csv` |
| 12 | `python pipeline/02_segment_level/rev8_matching_sensitivity.py` (options `--seeds`, `--n-boot` (default 2000), `--modes quartile,decile,caliper,caliper_exact`, `--models LR,RF`, `--cal`) | depends on seeds | `rev8_matching_sensitivity.csv`, `rev8_matching_summary.csv` |
| 13 | `python pipeline/02_segment_level/rev13_matching_table.py` | minutes | `rev13_bins.csv`, `rev13_length_before_after.csv`, `rev13_sampling.csv` |
| 14 | `python pipeline/02_segment_level/rev10_adjacency.py` | minutes | `rev10_cluster_cv_gap300.csv`, `rev10_cluster_cv_gap3600.csv` |
| 15 | `python pipeline/02_segment_level/rev18_official_split.py` | minutes | `rev18_official_split.csv` |
| 16 | `python pipeline/04_estimator_controls/rev16_position_dependence.py`, then `rev9_position_adjusted.py` | minutes | `rev16_position_dependence.csv`, `rev9_position_adjusted.csv` |
| 17 | `python pipeline/05_window_power/rev12_window_primary.py` (`--seeds 5`) | minutes | `rev12_window_primary.csv` |
| 18 | `python pipeline/05_window_power/rev17_window_by_channel.py` (or the restartable `rev17b_window_by_channel.py`) | minutes | `rev17_window_by_channel.csv` |
| 19 | `python pipeline/05_window_power/rev14_inject_hf.py`; `rev11_repro.py` | minutes | `rev14_inject_hf.csv`, `rev11_repro.csv` |

After step 19, `python pipeline/08_figures/rev19_collect.py` and `python pipeline/08_figures/make_final_numbers.py` rebuild the collected numbers (`FINAL_NUMBERS.md`, copied to `ledger/`).

\*Rough values from runs on one machine with several jobs sharing CPU/GPU; not benchmarks. Check each script's `--help` for options.

### Launchers

`pipeline/run_all.sh` and `pipeline/run_rev6.sh` are the scripts used to run jobs in parallel. They are provided as templates and contain author-specific paths (`cd`, virtual-environment `source`) that should be adapted to your setup before use. `run_all.sh` launches GPU jobs on GPU 0 only. The second-revision scripts were run individually and have no launcher.

## Method summary

**Representations and statistics.** Level, first difference (`dx`) and second difference (`d2x`). At a pivot, the series is split into pre and post windows after a burn-in of 5 ticks, with at least 5 points per window; unless a fixed half-length is stated, the post window runs to the end of the segment (full remainder). Three statistics are computed for each representation: standardised mean shift (pooled SD), standardised mean shift (pre-window SD) and log variance ratio `ln(var_post/var_pre)`. A statistic is undefined (NaN) if a window has fewer than 5 points or zero variance. Effect size is the probability of superiority `A = U/(n1 n2)` (Mann-Whitney U with mid-ranks); `A = 0.5` means no difference. Intervals are 95% percentile intervals from a segment-clustered bootstrap (anomalous and normal segments resampled independently; 1,000 resamples for onset contrasts, **2,000 for segment-level analyses**). The segment-level bootstrap resamples fixed out-of-fold predictions averaged over three cross-validation repeats; models are not refitted and the matching is not redrawn within a resample, so variability from matching and retraining is reported separately (matching redraws, repeated cross-validation, seeds). P values are two-sided and descriptive; they do not account for clustering, and no multiplicity adjustment is applied.

**Primary onset estimator (KF-BOCPD).** Bayesian online change-point detection with a normal-inverse-gamma observation model (hazard 1/250, `kappa_max` 40) applied to Kalman innovations (local linear trend, channel-specific noise). Onset = median of 200 Monte Carlo draws. **Reliability grades are assigned from the number of valid Monte Carlo draws per segment: high >= 100, medium >= 30, low 1-29, no valid draw excluded** (observed: 101-200 valid draws for the 176 high-grade onsets, 39 for the one medium, 1 for the one low); high and medium are retained. The estimator is variance-sensitive (synthetic validation in `rev3`: firing in 47.7% of simulations with a sustained threefold variance increase, 5.7% with mean shifts, 2.3% with slope changes and 1.7% with no change). Its sample is defined by detection: of 386 anomalous segments in the five onset channels, 203 showed no detected change-point pattern, 4 were too short and 1 had no admissible window; of the 178 detected, 176 were high, 1 medium and 1 low (not retained), giving 177 onsets (46% of eligible anomalous segments). The onset sample therefore consists of segments with clearly detectable change-points.

**Channel screening.** The onset-level channels were selected by the MCC of a change-point detector (a segment is flagged anomalous when the detector fires; segment labels as reference; configuration with the highest training macro-MCC, forgetting on and mixture off, 0.308). CADC0892 (34 anomalous / 177 nominal) gave MCC -0.09 [-0.27, 0.05]; the five analysed channels had lower bounds of 0.07-0.64. The criterion rests on detector performance, not on the feature contrasts, and is permissive (CADC0888 and CADC0894: lower bound 0.19, false-alarm rates 0.39 and 0.80).

**Comparison estimators.** PELT (penalties 3 and 5, `ruptures`, L2 cost, minimum segment length 5), CUSUM (k = 0.5, h = 5.0), and a level-input BOCPD. "PELT" without a penalty means PELT(3). All settings are in Supplementary Table S14 of the manuscript.

**Random pivots.** For each channel a relative position is drawn from that channel's relative onset positions; pivot `tau = clip(round(rho*n), 10, n-5)`; five pivots per normal segment, from up to 300 normal segments per channel, seed 42. Normal segments are those evaluated by the primary estimator pipeline (`ev_n`); this explains, for example, 152 x 5 = 760 pivots in CADC0888 and 299 x 5 = 1,495 in CADC0872.

**Pseudo-onsets and position adjustment.** The same estimator applied to normal segments. The primary estimator produced no detections in CADC0872/0873 and 4 in CADC0874, so for it the control is quantitatively informative in CADC0888 and CADC0894 only (firing rates by segment length are in `rev1_firing_by_length.csv`). Because the log variance ratio of nominal segments depends on pivot position (`rev16`), true onsets and pseudo-onsets are compared with position-stratified A (five relative-position bins: 0-0.3, 0.3-0.45, 0.45-0.6, 0.6-0.75, 0.75-1; sample-weighted within bins with at least three observations per group) and with a regression of the log variance ratio on group, position and position squared (`rev9_position_adjusted.py`; segment-level bootstrap). PELT and CUSUM also allow comparisons in CADC0872-0874.

**Segment-level analysis.** Logistic regression (balanced) and random forest (**200 trees**, maximum depth 6, balanced; the tabular models of `rev5` use 300 trees), stratified five-fold cross-validation (one sample per segment), three repeats; features are median-imputed (channel median; the feature table has no missing values) and quantile-transformed within training folds. Feature sets: covariates only (length, duration, sampling interval), level, dispersion, the four benchmark-distributed derivative features, our derivative set (adds first- and second-difference roughness, `rough1 = Var(dx)/Var(x)`, `rough2 = Var(d2x)/Var(dx)`), and all features. **Length matching** pairs anomalous and nominal segments one-to-one within per-channel quartile bins of log length (bin edges from the pooled segments of the channel; random sampling without replacement; seed 0 for the analysed draw). Sensitivity analyses (`rev8_matching_sensitivity.py`): redrawn quartile matchings and calliper matching on log length (0.2, 0.3, 0.5). Independence checks: segments joined into temporal clusters (gap <= 300 s or <= 3,600 s) used as cross-validation groups (`rev10_adjacency.py`), and the benchmark's official train/test split (`rev18_official_split.py`; unmatched).

**Window scan and injection.** Window half-lengths 8, 10, 15, 20, 30, 50 ticks and the full segment. Scans with PELT(3) and CUSUM onsets (`rev10`; five seeds, grouped cross-validation) use samples that change with window length. The primary-estimator scan (`rev12_window_primary.py`) uses the 177 retained onsets and, per seed, 1,000 random-pivot negatives with clipped windows, so the sample is fixed across window lengths; channel-level scans (`rev17`) use three seeds and windows of +/-8, 15, 30, 50 and full. Injection: mean shifts (2, 5, 10 sigma), variance increases (x2, x3, x5) and slopes (0.05, 0.15, 0.5 sigma/tick) added at a known position (40-60% of the segment) to real normal segments (oracle pivot); estimator recovery is scored within +/-5 ticks. The difference-domain injection (`rev14`) scales the high-frequency component (residual from a 9-tick moving average) by x2, x3 or x5 and rescales the low-frequency component to preserve total variance where possible.

**Sequence models (sensitivity analysis).** 1D CNN, TCN, BiLSTM, BiGRU and a small Transformer on three-channel windows (level, `dx`, `d2x`) of +/-15 ticks, under window-wise z-scoring or global robust scaling. Folds are formed by segment. Within each training fold, 15% of segments are held out as an inner validation set for early stopping (patience 6, up to 50 epochs, best-epoch restoration); the outer fold is used only for prediction. Seeds 1, 2, 3 and 42 change the fold assignment, the inner split and the weight initialisation. A simplified state-space block (not the published Mamba) is included as an exploratory variant. These results are not used to draw conclusions.

**Operating points.** The sequence scripts can also print recall, false-alarm rate and precision at a Youden threshold. These are selected on the same out-of-fold predictions and are best read as upper-range values; they are not part of the reported results.

## Reference values for checking a reproduction

Sample sizes (see `ledger/numbers_ledger.csv`; each analysis uses its own sample):

| Analysis | n | Positive / negative |
|---|---|---|
| Segment level (six channels) | 1,940 | 420 / 1,520 |
| Segment level, length-matched (quartile, seed 0) | 782 | 391 / 391 pairs (131, 105, 40, 60, 34, 21 for 0872, 0873, 0874, 0888, 0892, 0894) |
| Onset sample (primary estimator) | 177 onsets | 386 anomalous segments in five channels |
| Random pivots (primary estimator) | 4,980 | five per evaluated normal segment |
| Window scan, primary-estimator onsets | 1,177 per seed | 177 onsets / 1,000 random pivots (five seeds; fixed across window lengths) |
| Injection analysis | 406 | 179 injected / 227 unchanged segments |
| Tabular models (KF-BOCPD, nine statistics defined) | 4,961 | 168 / 4,793 (1,163 segment groups) |
| Seventeenth-model sensitivity (three statistics defined) | 4,974 | 168 / 4,806 |
| Sequence, random negatives (PELT(3)) | 2,693 | 297 / 2,396 (prevalence 11.0%) |
| Sequence, pseudo-onset negatives (PELT(3)) | 784 | 297 / 487 (prevalence 37.9%) |

Segment-level length-matched AUC of the derivative set (first-round output, `outputs/tables/rev8_segment_level.csv`; CADC0892 and CADC0894 are inconclusive, see "Summary of results"):

| Channel | Logistic regression | Random forest |
|---|---|---|
| CADC0872 | 0.962 | 0.976 |
| CADC0873 | 0.954 | 0.975 |
| CADC0874 | 0.980 | 0.993 |
| CADC0888 | 0.963 | 0.973 |
| CADC0892 | 0.934 | 0.928 |
| CADC0894 | 0.543 | 0.816 |

Increment of the derivative set over the four distributed derivative features, length-matched, 2,000 resamples (`outputs/tables/rev8b_segment_level_boot2000.csv`, `stratum = len_matched`, `name = deriv-provided4`; difference in AUC [95% interval]):

| Channel | Logistic regression | Random forest |
|---|---|---|
| CADC0872 | +0.052 [0.027, 0.082] | +0.064 [0.037, 0.090] |
| CADC0873 | +0.017 [-0.002, 0.041] | +0.051 [0.017, 0.091] |
| CADC0874 | +0.017 [-0.004, 0.047] | +0.046 [0.014, 0.089] |
| CADC0888 | +0.021 [-0.003, 0.050] | +0.016 [0.003, 0.029] |
| CADC0892 | +0.054 [0.006, 0.100] | +0.059 [0.003, 0.106] |

Onset versus random pivots, first-difference variance ratio, primary estimator (`outputs/tables/rev2_symmetric_A_ci.csv`, `config = rest_k5`): A = 0.968 (CADC0872), 0.976 (CADC0873), 0.865 (CADC0874), 0.761 (CADC0888), 0.865 (CADC0894).

Window scan with primary-estimator onsets (`outputs/tables/rev12_window_primary.csv`, `Fig5_window_scan_source_data.csv`): AUC 0.95-0.99 with logistic regression or random forest in every window from +/-8 ticks to the remainder of the segment (channels pooled).

Tolerances: `rev8b` reproduces `rev8` to within 1.5e-5 (same seeds). Bootstrap intervals depend on the number of resamples and the seed; with 300 instead of 2,000 resamples, lower bounds near zero can change sign. Sequence-model AUCs vary with the seed (SD roughly 0.01-0.03 per model) and may differ in the second or third decimal across hardware and library versions (GPU kernels are not deterministic).

## Result-to-script map

| Result | Script | Output file |
|---|---|---|
| Sample flow and counts | `rev_common.py`, `paper2_pipeline.py`, `ledger/numbers_ledger.csv` | `ledger/numbers_ledger.csv` |
| Segment-level separation and increment over distributed features | `rev8_segment_level.py`, `rev8b_segment_level.py` (`--n-boot 2000`) | `rev8_segment_level.csv`, `rev8b_segment_level.csv`, `rev8b_segment_level_boot2000.csv` |
| Roughness ablation | `rev8c_rough_ablation.py` | `rev8c_rough_ablation.csv` |
| Matching redraws and calliper sensitivity | `rev8_matching_sensitivity.py` | `rev8_matching_sensitivity.csv`, `rev8_matching_summary.csv` |
| Length distributions before/after matching; sampling interval | `rev13_matching_table.py` | `rev13_length_before_after.csv`, `rev13_bins.csv`, `rev13_sampling.csv` |
| Temporal clustering | `rev10_adjacency.py` | `rev10_cluster_cv_gap300.csv`, `rev10_cluster_cv_gap3600.csv` |
| Official train/test split | `rev18_official_split.py` | `rev18_official_split.csv` |
| Onset versus random-pivot contrasts with clustered CIs | `rev2_symmetric_ci.py` | `rev2_symmetric_A_ci.csv` |
| Estimator matrix and pseudo-onset controls | `rev4_estimator_matrix.py` | `rev4_onsets.csv`, `rev4_firing_rates.csv`, `rev4_estimator_matrix.csv` |
| Estimator agreement | `rev9_estimator_agreement.py` | `rev9_estimator_agreement.csv` |
| Position dependence in nominal segments | `rev16_position_dependence.py` | `rev16_position_dependence.csv` |
| Position-adjusted pseudo-onset comparison | `rev9_position_adjusted.py` | `rev9_position_adjusted.csv` |
| Synthetic validation of the estimator | `rev3_synthetic.py` | log / table |
| Window scan, PELT and CUSUM onsets | `rev10_window_scan.py` | `rev10_window_scan.csv` |
| Window scan, primary-estimator onsets (fixed sample) | `rev12_window_primary.py` | `rev12_window_primary.csv`, `Fig5_window_scan_source_data.csv`, `outputs/figures/Fig5_window_scan.pdf` |
| Channel-level window scan | `rev17_window_by_channel.py`, `rev17b_window_by_channel.py` | `rev17_window_by_channel.csv` |
| Injection analysis | `rev11_injection.py`, `rev11_repro.py` | `rev11_injection_auc.csv`, `rev11_estimator_recovery.csv`, `rev11_repro.csv` |
| Difference-domain injection | `rev14_inject_hf.py` | `rev14_inject_hf.csv` |
| Collected numbers | `rev19_collect.py`, `make_final_numbers.py` | `ledger/FINAL_NUMBERS.md` |
| Sequence-model sensitivity analysis | `rev6_seq_models.py` | `rev6_auc*.csv`, `rev6_seed_model_long.csv` |
| Attribution baselines | `rev12_seq_attr.py` | `rev12_attr_baselines.csv` |
| Seventeenth-model sensitivity | `rev5_models.py`, `rev7_mlp_attrib.py` | `rev7_attrib_sensitivity.csv` |
| Detector firing rate by segment length | `rev1_estimator_control.py` | `rev1_firing_by_length.csv` |

Output files not listed under `outputs/tables/` (for example the full `rev8_matching_sensitivity.csv` and `rev16_position_raw.csv`) are regenerated by the scripts and are not committed.

## Randomness and determinism

Seed 42 is the default (`numpy`, `torch`); sequence-model seeds 1, 2, 3 and 42 were run. Pivot sampling uses `numpy.random.default_rng` with fixed seeds in the code. The analysed length-matching draw uses seed 0; redraws and calliper matching use further matching seeds. Random forests may use multiple threads. GPU runs were not made deterministic.

## Scope and extensions

- The primary-estimator onset files (`stage2_*`) are provided as fixed inputs; see the reproduction scope note above.
- Sequence-model and attribution analyses use PELT(3) onsets, one attribution seed and a single estimator, and serve as sensitivity analyses that complement the main results.
- The pseudo-onset control for the primary estimator is quantitatively informative in two channels (CADC0888, CADC0894); results depend on pivot position and sample size. PELT and CUSUM extend the position-adjusted comparison to CADC0872-0874.
- Onset-level channels were selected using detector performance (CADC0892 was not carried into the onset-centred analysis because the detector did not separate anomalous from nominal segments there), so the onset sample emphasises clearly detectable cases. CADC0892 is covered by the segment-level analysis.
- The window scans do not apply length matching. Temporal clustering of segments is a boundary condition: the result was stable in the two channels with many clusters and could not be resolved in the others (few clusters at larger gaps; not estimable in CADC0892).
- Different analyses use different samples (see the ledger); sequence and tabular results are compared only within the same sample.
- Launcher scripts contain author-specific paths and serve as templates.
- External-dataset replication (hypothesis H5) was not performed; the ESA Anomaly Detection Benchmark (ESA-ADB) is the natural next dataset.

## Legacy code (earlier implementation)

`legacy_v1/` contains the scripts of the earlier implementation (`00_eda_verify.py` ... `04_placebo_contrast.py`) and its README. They implement the placebo contrast, the sixteen-model attribution study, Kendall's W and a binomial calculation, as well as an early-stopping protocol that monitored the held-out fold (replaced in the current pipeline by an inner validation split). They are kept for transparency and reference.

## Citation and licence

Please cite the benchmark: Ruszczak, B., Kotowski, K., Evans, D. & Nalepa, J. The OPS-SAT benchmark for detecting anomalies in satellite telemetry. *Sci. Data* 12, 710 (2025). A citation for this repository (with a Zenodo DOI) will be added after the archived release.

Code: MIT (see `LICENSE`). Derived data: CC BY 4.0.
