# Changelog

## v2.0.0-revision (revision of the manuscript)
- New pipeline: segment-level analysis, symmetric statistics with segment-clustered CIs, pseudo-onset control, estimator matrix, window scan, injection analysis, sequence models with an inner validation split.
- Original submission code moved to `legacy_v1/` (tag `v1-original-submission`); its conclusions are superseded.
- Withdrawn claims: rate-of-change variance "marks onset"; sixteen models "never rely on level".
- All analyses are exploratory; analysis plan recorded 14 October 2026 after exploratory work.
- Pinned environment in `env/requirements.lock.txt`; sample sizes in `ledger/numbers_ledger.csv`.

## v1-original-submission
- Code as submitted originally (placebo contrast, sixteen-model attribution, Kendall W).

## v2.1.0-revision (second-round revision, Scientific Reports)
- Segment-level bootstrap recomputed with 2,000 resamples (rev8b_segment_level.py --n-boot 2000; output: rev8b_segment_level_boot2000.csv)
- Matching redraws and caliper sensitivity: rev8_matching_sensitivity.py (the script cited in the manuscript as the supplementary matching script; outputs rev8_matching_sensitivity.csv, rev8_matching_summary.csv). It is a separate script from rev8_segment_level.py.
- Length-matching tables (rev13), temporal-cluster CV (rev10_adjacency), official train/test split (rev18)
- Window scan with primary-estimator onsets on a fixed sample (rev12_window_primary) and channel-level scans (rev17, rev17b)
- Position dependence (rev16) and position-adjusted pseudo-onset comparison (rev9_position_adjusted)
- Difference-domain injection (rev14_inject_hf); reproduction check (rev11_repro)
- Shared helpers rev_seg_common.py and rev_win_common.py are in src/common; numbers ledger refreshed (ledger/FINAL_NUMBERS.md)
- Set OPSSAT_BASE_DIR (and optionally OPSSAT_OUT_DIR) before running; no absolute paths are hard-coded in the new scripts
