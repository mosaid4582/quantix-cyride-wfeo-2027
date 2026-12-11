# CyRide ML Dataset — Cleaned & Verified Handover (v2)

**Project:** WFEO Hackathon 2027 — Estimating Unmet Passenger Demand at Peak Hours
**Status:** Full 18-month audit & leakage-safe ML cleaning completed (Train-only hierarchical imputation + complete raw CSV/Parquet mirror)

## What Was Cleaned vs. Original `WFEO data copy`

| Metric | Before (Raw ML Parquet) | After (Cleaned ML Parquet) |
|---|---:|---:|
| Total Hourly Rows (18 months) | 3,585,157 | 3,585,157 |
| Columns per Parquet | 41 | 52 |
| Post-hoc Leakage Columns (`audit_*`, `flag_*`) | 6 | 0 |
| Missing Cells in Predictors | 4,496,608 | 0 |
| Exact Duplicate Rows | 0 | 0 |
| `mean_scheduled_headway_minutes` Max | 9,480.0 min | Capped at Train p99 (730.0 min) |

## Key Upgrades in v2
1. **Hierarchical Train-Only Median Imputation (Zero Leakage):** Instead of a flat global median (which collapses to `0.0` on sparse boardings lags), missing values are imputed using train-only `(route_id, local_hour)` medians -> `local_hour` medians -> global train median, alongside 9 explicit binary `isna_*` flags so missing service is never confused with `0` demand.
2. **Raw `.csv` & `.md` Files Preserved:** All documentation CSVs and `manifest_cleaned.csv` are stored as raw `.csv` files (not Google Sheets), ready for direct `pd.read_csv()` loading.
3. **Complete Folder Parity:** Includes `ml/` (18 cleaned monthly Parquet files), `dashboard/` (18 original un-imputed dashboard Parquet files), `documentation/` (schemas, reports, validation, outlier plot), and `scripts/` (`cyride_data_cleaning.py` + original `scripts.zip`).

## Chronological Splits & Class Imbalance (`target_high_crowding`)

| Split | Period | Total Rows | Eligible Crowding | Positives (>=85%) | Positive Rate | Neg:Pos Ratio |
|---|---|---:|---:|---:|---:|---:|
| `train` | Oct 2021 – Sep 2022 | 2,339,252 | 2,030,829 | 3,905 | 0.1923% | 519.1:1 |
| `validation` | Oct 2022 – Dec 2022 | 618,390 | 511,982 | 1,449 | 0.2830% | 352.3:1 |
| `test` | Jan 2023 – Mar 2023 | 627,515 | 512,190 | 2,098 | 0.4096% | 243.1:1 |
