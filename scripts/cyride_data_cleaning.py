"""
CyRide Public Transport — Full Data Cleaning & Leakage-Safe Preprocessing Pipeline
WFEO Hackathon 2027: Predicting High Crowding (occupancy >= 85%) & Hourly Boardings

Requirements (install in your local / Colab environment):
    pip install pandas numpy pyarrow scikit-learn matplotlib

Usage:
    # Run on a folder containing monthly ml_features_*.parquet files (recommended):
    python3 cyride_data_cleaning.py --input-path path/to/ml_folder --output-dir ./cleaning_outputs --target crowding

    # Or run on a single CSV / Parquet file (for hourly boardings regression):
    python3 cyride_data_cleaning.py --input-path path/to/ml_features_2021_10.parquet --target boardings

Steps covered:
    1. Inspection (shape, dtypes, missingness, duplicates, main findings)
    2. Duplicate removal & principled dropping of IDs, constant, and leakage columns
    3. Type fixing & text standardization (strip, lowercase, whitespace/spelling)
    4. Missing-value handling (train-only median/mode + missingness flags; never zero-fill)
    5. Outlier detection (IQR on train + diagnostic plots) & domain-safe capping/retention
    6. Categorical encoding (ordinal + one-hot) & numeric scaling inside sklearn Pipeline
    7. Chronological time-based split (train / validation / test — never random)
    8. Target class-imbalance analysis & handling recommendations
    9. Before/after report & remaining risks
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend for saving diagnostic plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


# =============================================================================
# CONFIGURATION — Predictor Allowlist & Column Roles (from ml_schema.csv)
# =============================================================================
ALLOWLIST_PREDICTORS: List[str] = [
    "local_hour",
    "local_day_of_week",
    "local_month",
    "is_weekend",
    "is_peak_period",
    "scheduled_stop_visits",
    "mean_scheduled_headway_minutes",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "boardings_lag_2h",
    "boardings_lag_3h",
    "boardings_lag_24h",
    "boardings_lag_168h",
    "occupancy_lag_24h",
    "occupancy_lag_168h",
    "boardings_same_hour_mean_7d",
    "boardings_same_hour_count_7d",
    "boardings_same_hour_mean_28d",
    "boardings_same_hour_count_28d",
]

LEAKAGE_AUDIT_COLS: List[str] = [
    "audit_observed_visits",
    "audit_valid_boarding_events",
    "audit_valid_occupancy_events",
    "audit_scheduled_coverage_pct",
    "flag_dst_transition",
    "flag_study_boundary",
    "route_name",  # High-level audit label; redundant with route_id & outside allowlist
]

TARGET_MAP: Dict[str, Tuple[str, str]] = {
    "crowding": ("target_high_crowding", "eligible_crowding"),
    "boardings": ("target_recorded_boardings", "eligible_boardings"),
    "occupancy": ("target_max_occupancy_pct", "eligible_occupancy"),
}


# =============================================================================
# CUSTOM TRANSFORMER — Train-Only Upper-Percentile Capper (Step 5)
# =============================================================================
class TrainFittedUpperCapper(BaseEstimator, TransformerMixin):
    """
    Caps (winsorizes) selected columns at a high percentile fitted ONLY on train.
    Used for schedule-gap artifacts like `mean_scheduled_headway_minutes`
    (which can reach 9,440 min across multi-day gaps) while preserving real
    rush-hour demand spikes in boardings/occupancy columns.
    """

    def __init__(self, upper_quantile: float = 0.99):
        self.upper_quantile = upper_quantile
        self.upper_bounds_: np.ndarray | None = None

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        for col_idx, bound in enumerate(self.upper_bounds_):
            if not np.isnan(bound):
                arr[:, col_idx] = np.minimum(arr[:, col_idx], bound)
        return arr

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# =============================================================================
# DATA LOADING HELPER
# =============================================================================
def load_dataset(input_path: str) -> pd.DataFrame:
    """Load a single CSV/Parquet file or concatenate monthly Parquet files in a folder."""
    p = Path(input_path)
    if p.is_dir():
        parquet_files = sorted(glob.glob(str(p / "ml_features_*.parquet")))
        if not parquet_files:
            parquet_files = sorted(glob.glob(str(p / "*.parquet")))
        if not parquet_files:
            csv_files = sorted(glob.glob(str(p / "*.csv")))
            if not csv_files:
                raise FileNotFoundError(f"No Parquet or CSV files found in {input_path}")
            print(f"Loading {len(csv_files)} CSV file(s) from {input_path}...")
            return pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        print(f"Loading {len(parquet_files)} Parquet file(s) from {input_path}:")
        for f in parquet_files:
            print(f"  - {Path(f).name}")
        return pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)

    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"Unsupported file format: {p.suffix}")


# =============================================================================
# STEP 1: INSPECT DATASET
# =============================================================================
def step1_inspect(df: pd.DataFrame) -> Dict[str, object]:
    """Print shape, dtypes, missing values per column, duplicates, and main findings."""
    print("\n" + "=" * 78)
    print("STEP 1: INITIAL DATASET INSPECTION")
    print("=" * 78)

    n_rows, n_cols = df.shape
    exact_dups = int(df.duplicated().sum())
    key_cols = [c for c in ["feed_id", "route_id", "stop_id", "hour_start"] if c in df.columns]
    key_dups = int(df.duplicated(subset=key_cols).sum()) if len(key_cols) == 4 else 0

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "nunique": df.nunique(dropna=False),
        }
    )

    print(f"Shape: {n_rows:,} rows x {n_cols} columns")
    print(f"Exact duplicate rows: {exact_dups:,}")
    print(f"Duplicate composite keys ({', '.join(key_cols)}): {key_dups:,}")
    print("\nColumn overview:")
    print(summary.to_string())

    cols_with_missing = summary[summary["missing_count"] > 0]
    print("\nMain Inspection Findings:")
    print(f"  1. Dataset has {n_rows:,} hourly stop-route records and {n_cols} columns.")
    print(f"  2. Exact duplicates = {exact_dups:,}; composite-key duplicates = {key_dups:,}.")
    if len(cols_with_missing):
        top_col = cols_with_missing["missing_pct"].idxmax()
        print(f"  3. {len(cols_with_missing)} columns contain missing values "
              f"(highest: {top_col} at {cols_with_missing.loc[top_col, 'missing_pct']:.2f}%).")
    else:
        print("  3. No missing values detected.")
    if "audit_observed_visits" in df.columns:
        print("  4. Contains post-hoc audit_* columns and 3 target columns side-by-side — "
              "MUST be excluded from predictors to prevent target leakage.")

    return {
        "raw_rows": n_rows,
        "raw_cols": n_cols,
        "raw_total_missing": int(df.isna().sum().sum()),
        "exact_dups": exact_dups,
    }


# =============================================================================
# STEP 2: REMOVE EXACT DUPLICATES & DROP NON-VALUABLE / LEAKAGE COLUMNS
# =============================================================================
def step2_deduplicate_and_drop(
    df: pd.DataFrame, target_task: str = "crowding"
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Tuple[str, str]]]:
    """
    Remove exact duplicates, detect constant columns, separate IDs for grouping,
    and drop leakage/non-allowlisted columns with an explicit reason for each.
    """
    print("\n" + "=" * 78)
    print("STEP 2: DUPLICATE REMOVAL & PRINCIPLED COLUMN DROPPING")
    print("=" * 78)

    df = df.copy()
    before_rows = len(df)
    df = df.drop_duplicates()
    removed_dups = before_rows - len(df)
    print(f"Removed {removed_dups:,} exact duplicate row(s).")

    target_col, elig_col = TARGET_MAP[target_task]
    other_targets = [t for k, (t, _) in TARGET_MAP.items() if k != target_task]
    other_elig = [e for k, (_, e) in TARGET_MAP.items() if k != target_task]

    # Retain IDs & timestamp separately for evaluation/grouping (not fed into X)
    meta_cols = [c for c in ["feed_id", "route_id", "stop_id", "route_name", "hour_start", "ml_split"] if c in df.columns]
    meta_df = df[meta_cols].copy()

    dropped_reasons: List[Tuple[str, str]] = []

    # 1. Constant (zero-variance) columns
    for col in df.columns:
        if col in [target_col, elig_col, "hour_start", "ml_split"]:
            continue
        if df[col].nunique(dropna=False) <= 1:
            dropped_reasons.append((col, "Constant column (<=1 unique value; zero predictive signal)"))

    # 2. Raw ID columns (kept in meta_df, excluded from model features)
    for col in ["feed_id", "route_id", "stop_id"]:
        if col in df.columns and col not in [c for c, _ in dropped_reasons]:
            dropped_reasons.append(
                (col, "Identifier column (retained in metadata for grouping/evaluation; excluded from X per predictor_allowlist.csv)")
            )

    # 3. Leakage / post-hoc audit columns
    for col in LEAKAGE_AUDIT_COLS:
        if col in df.columns and col not in [c for c, _ in dropped_reasons]:
            reason = (
                "Post-hoc audit/context column — unavailable at prediction time (DATA LEAKAGE risk)"
                if col.startswith("audit_") or col.startswith("flag_")
                else "Audit display label outside predictor_allowlist.csv"
            )
            dropped_reasons.append((col, reason))

    # 4. Other target & eligibility columns (prevent cross-target leakage)
    for col in other_targets + other_elig:
        if col in df.columns and col not in [c for c, _ in dropped_reasons]:
            dropped_reasons.append(
                (col, f"Non-active target/eligibility column for '{target_task}' task (prevents target leakage)")
            )

    cols_to_drop = [c for c, _ in dropped_reasons if c in df.columns]
    print(f"\nDropping {len(cols_to_drop)} column(s) from the modeling table:")
    for col, reason in dropped_reasons:
        print(f"  - {col:32s}: {reason}")

    df_reduced = df.drop(columns=cols_to_drop)
    return df_reduced, meta_df, dropped_reasons


# =============================================================================
# STEP 3: FIX TYPES, CLEAN TEXT COLUMNS & FILTER TARGET ELIGIBILITY
# =============================================================================
def step3_fix_types_and_clean_text(
    df: pd.DataFrame, meta_df: pd.DataFrame, target_task: str = "crowding"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Standardize timestamps, numeric/boolean types, clean text columns
    (strip, lowercase, collapse spaces), derive leakage-safe categorical bands,
    and filter to eligible target rows.
    """
    print("\n" + "=" * 78)
    print("STEP 3: TYPE FIXING, TEXT STANDARDIZATION & ELIGIBILITY FILTERING")
    print("=" * 78)

    df = df.copy()
    meta_df = meta_df.copy()

    # 1. Timestamp conversion & chronological sorting
    df["hour_start"] = pd.to_datetime(df["hour_start"], errors="coerce")
    meta_df["hour_start"] = df["hour_start"]
    bad_ts = int(df["hour_start"].isna().sum())
    if bad_ts > 0:
        print(f"Dropping {bad_ts:,} row(s) with unparseable `hour_start`.")
        valid_ts = df["hour_start"].notna()
        df = df.loc[valid_ts].copy()
        meta_df = meta_df.loc[valid_ts].copy()

    sort_order = df["hour_start"].argsort(kind="mergesort")
    df = df.iloc[sort_order].reset_index(drop=True)
    meta_df = meta_df.iloc[sort_order].reset_index(drop=True)

    # 2. Clean text columns (strip, lowercase, collapse internal whitespace, unify spelling)
    for frame_name, frame in [("modeling df", df), ("metadata df", meta_df)]:
        text_cols = frame.select_dtypes(include=["object", "string"]).columns.tolist()
        for col in text_cols:
            frame[col] = (
                frame[col]
                .astype("string")
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
                .str.lower()
            )
            if col == "ml_split":
                frame[col] = frame[col].replace({"val": "validation", "valid": "validation"})
        if text_cols:
            print(f"Cleaned text columns in {frame_name}: {text_cols}")

    # 3. Enforce boolean and numeric dtypes
    for bcol in ["is_weekend", "is_peak_period", "eligible_boardings", "eligible_occupancy", "eligible_crowding"]:
        if bcol in df.columns:
            df[bcol] = df[bcol].astype("boolean")

    numeric_candidates = [
        c for c in ALLOWLIST_PREDICTORS
        if c in df.columns and c not in ["is_weekend", "is_peak_period"]
    ]
    for ncol in numeric_candidates:
        df[ncol] = pd.to_numeric(df[ncol], errors="coerce")

    # 4. Derive leakage-safe categorical features strictly from allowlisted calendar columns
    #    - Ordered categorical: `time_of_day_band` (ordinal)
    #    - Nominal categorical: `season` (one-hot)
    def map_time_band(h: int) -> str:
        if 0 <= h < 6:
            return "early_morning"
        if 6 <= h < 10:
            return "am_peak"
        if 10 <= h < 15:
            return "midday"
        if 15 <= h < 19:
            return "pm_peak"
        return "evening_night"

    def map_season(m: int) -> str:
        if m in (12, 1, 2):
            return "winter"
        if m in (3, 4, 5):
            return "spring"
        if m in (6, 7, 8):
            return "summer"
        return "fall"

    df["time_of_day_band"] = df["local_hour"].map(map_time_band).astype("object")
    df["season"] = df["local_month"].map(map_season).astype("object")

    # 5. Filter to eligible target rows (never treat missing/ineligible targets as zero)
    target_col, elig_col = TARGET_MAP[target_task]
    before_elig = len(df)
    eligible_mask = (df[elig_col] == True) & df[target_col].notna()
    df = df.loc[eligible_mask].reset_index(drop=True)
    meta_df = meta_df.loc[eligible_mask].reset_index(drop=True)
    if target_task == "crowding":
        df[target_col] = df[target_col].astype("int8")
    else:
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce").astype("float32")

    print(f"Filtered to eligible '{target_task}' rows: {len(df):,} / {before_elig:,} "
          f"(dropped {before_elig - len(df):,} ineligible/missing-target rows).")
    return df, meta_df


# =============================================================================
# STEP 7 (RUN BEFORE FITTING STATS TO PREVENT LEAKAGE): TIME-BASED SPLIT
# =============================================================================
def step7_time_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split strictly by time (Train / Validation / Test). NEVER random split.
    Uses official `ml_split` column when present (Oct 2021-Sep 2022 / Oct-Dec 2022 / Jan-Mar 2023),
    otherwise falls back to a chronological 70% / 15% / 15% split by `hour_start`.
    """
    print("\n" + "=" * 78)
    print("STEP 7 (PRE-FIT): CHRONOLOGICAL TIME-BASED SPLIT (NO RANDOM SPLITTING)")
    print("=" * 78)

    if "ml_split" in df.columns and {"train", "validation", "test"}.issubset(set(df["ml_split"].dropna().unique())):
        train_df = df[df["ml_split"] == "train"].copy()
        val_df = df[df["ml_split"] == "validation"].copy()
        test_df = df[df["ml_split"] == "test"].copy()
        print("Using official chronological `ml_split` column from CyRide handover.")
    else:
        df_sorted = df.sort_values("hour_start").reset_index(drop=True)
        n = len(df_sorted)
        t1, t2 = int(n * 0.70), int(n * 0.85)
        train_df = df_sorted.iloc[:t1].copy()
        val_df = df_sorted.iloc[t1:t2].copy()
        test_df = df_sorted.iloc[t2:].copy()
        print("Using chronological 70% / 15% / 15% split ordered by `hour_start`.")

    for name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        print(f"  {name:10s}: {len(part):9,} rows | {part['hour_start'].min()} -> {part['hour_start'].max()}")

    assert train_df["hour_start"].max() < val_df["hour_start"].min(), "Temporal overlap between Train and Val!"
    assert val_df["hour_start"].max() < test_df["hour_start"].min(), "Temporal overlap between Val and Test!"
    print("Temporal integrity check PASSED: train_max < val_min and val_max < test_min.")
    return train_df, val_df, test_df


# =============================================================================
# STEP 5: OUTLIER INSPECTION (IQR ON TRAIN + DIAGNOSTIC PLOTS)
# =============================================================================
def step5_check_outliers(train_df: pd.DataFrame, plot_path: Path) -> None:
    """
    Audit outliers using IQR on the training split only and save diagnostic plots.
    Decision rule:
      - KEEP real demand extremes (boardings_lag_*, occupancy_lag_*, same_hour_mean_*):
        extreme rush-hour demand is the exact phenomenon we want to predict.
      - CAP `mean_scheduled_headway_minutes` at the train 99th percentile inside the Pipeline:
        values up to ~9,440 min (~6.5 days) reflect multi-day schedule gaps, not within-day headways.
    """
    print("\n" + "=" * 78)
    print("STEP 5: OUTLIER AUDIT (IQR ON TRAIN SPLIT ONLY) & DIAGNOSTIC PLOTS")
    print("=" * 78)

    audit_cols = [
        "scheduled_stop_visits",
        "mean_scheduled_headway_minutes",
        "boardings_lag_2h",
        "boardings_lag_24h",
        "occupancy_lag_24h",
        "boardings_same_hour_mean_28d",
    ]
    audit_cols = [c for c in audit_cols if c in train_df.columns]

    rows = []
    for col in audit_cols:
        s = train_df[col].dropna()
        q1, med, q3 = s.quantile([0.25, 0.50, 0.75])
        p99 = s.quantile(0.99)
        iqr = q3 - q1
        hi = q3 + 1.5 * iqr
        n_out = int(((s < q1 - 1.5 * iqr) | (s > hi)).sum())
        action = (
            f"CAP at train p99 ({p99:.1f} min) — multi-day gap artifact"
            if col == "mean_scheduled_headway_minutes"
            else "KEEP — genuine peak/rush-hour demand signal"
        )
        rows.append(
            {
                "column": col,
                "median": round(med, 2),
                "p99": round(p99, 2),
                "max": round(s.max(), 2),
                "iqr_upper": round(hi, 2),
                "iqr_outlier_pct": round(n_out / len(s) * 100, 2),
                "action": action,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    plot_cols = [
        ("mean_scheduled_headway_minutes", "Mean Scheduled Headway (min) — Capped at Train p99"),
        ("boardings_lag_24h", "Boardings Lag 24h — Kept (Real Rush-Hour Spikes)"),
        ("occupancy_lag_24h", "Occupancy Lag 24h (%) — Kept (Bounded 0–100%)"),
        ("boardings_same_hour_mean_28d", "28-Day Same-Hour Mean Boardings — Kept"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("CyRide Train-Split Outlier Diagnostics (IQR & 99th Percentile)", fontsize=14, fontweight="bold")

    for ax, (col, title) in zip(axes.flat, plot_cols):
        if col not in train_df.columns:
            ax.set_visible(False)
            continue
        vals = train_df[col].dropna()
        p99 = vals.quantile(0.99)
        ax.boxplot(vals, vert=False, flierprops=dict(marker="o", markersize=2.5, alpha=0.25, color="#d9534f"))
        ax.axvline(p99, color="#0275d8", linestyle="--", linewidth=1.6, label=f"Train p99 = {p99:.1f}")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved outlier diagnostic plot to: {plot_path}")


# =============================================================================
# STEPS 4 & 6: LEAKAGE-SAFE IMPUTATION, ENCODING & SCALING PIPELINE
# =============================================================================
def build_preprocessing_pipeline() -> Tuple[ColumnTransformer, List[str]]:
    """
    Build a scikit-learn ColumnTransformer fitted strictly on X_train:
      - Capped numeric (`mean_scheduled_headway_minutes`):
          TrainFittedUpperCapper(p99) -> Median Imputer -> RobustScaler
      - Uncapped numeric (lags, rolling means, scheduled visits, cyclical sin/cos):
          Median Imputer (never zero-fill) -> RobustScaler
      - Explicit binary missingness indicators (unscaled 0/1 flags for all numeric cols with NaNs)
      - Binary flags (`is_weekend`, `is_peak_period`):
          Mode Imputer -> passthrough (0/1)
      - Ordered categorical (`time_of_day_band`):
          Mode Imputer -> OrdinalEncoder (explicit chronological order)
      - Nominal categorical (`season`):
          Mode Imputer -> OneHotEncoder(handle_unknown='ignore')
    """
    capped_num_cols = ["mean_scheduled_headway_minutes"]

    uncapped_num_cols = [
        "local_hour",
        "local_day_of_week",
        "local_month",
        "scheduled_stop_visits",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
        "boardings_lag_2h",
        "boardings_lag_3h",
        "boardings_lag_24h",
        "boardings_lag_168h",
        "occupancy_lag_24h",
        "occupancy_lag_168h",
        "boardings_same_hour_mean_7d",
        "boardings_same_hour_count_7d",
        "boardings_same_hour_mean_28d",
        "boardings_same_hour_count_28d",
    ]
    all_num_cols = capped_num_cols + uncapped_num_cols

    binary_cols = ["is_weekend", "is_peak_period"]
    ordinal_cols = ["time_of_day_band"]
    nominal_cols = ["season"]

    # Step 4 + 5 + 6: Headway pipeline (cap multi-day gaps -> median impute -> RobustScaler)
    capped_num_pipe = Pipeline(
        steps=[
            ("cap_p99", TrainFittedUpperCapper(upper_quantile=0.99)),
            ("impute_median", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    )

    # Step 4 + 6: Demand/schedule numeric pipeline (median impute -> RobustScaler)
    uncapped_num_pipe = Pipeline(
        steps=[
            ("impute_median", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    )

    # Explicit binary missingness flags (unscaled 0/1) so missing != zero demand
    missing_flag_pipe = MissingIndicator(features="missing-only", error_on_new=False)

    # Binary boolean pipeline (mode imputation -> 0/1)
    binary_pipe = Pipeline(
        steps=[
            ("impute_mode", SimpleImputer(strategy="most_frequent")),
        ]
    )

    # Ordered categorical pipeline (explicit chronological band order)
    ordinal_pipe = Pipeline(
        steps=[
            ("impute_mode", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[["early_morning", "am_peak", "midday", "pm_peak", "evening_night"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # Nominal categorical pipeline (one-hot encoding)
    nominal_pipe = Pipeline(
        steps=[
            ("impute_mode", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("headway_capped", capped_num_pipe, capped_num_cols),
            ("num_robust", uncapped_num_pipe, uncapped_num_cols),
            ("missing_flags", missing_flag_pipe, all_num_cols),
            ("bin_flags", binary_pipe, binary_cols),
            ("ord_time", ordinal_pipe, ordinal_cols),
            ("ohe_season", nominal_pipe, nominal_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    feature_cols = all_num_cols + binary_cols + ordinal_cols + nominal_cols
    return preprocessor, feature_cols


# =============================================================================
# STEP 8: CHECK TARGET CLASS IMBALANCE & RECOMMENDATIONS
# =============================================================================
def step8_check_imbalance(
    y_train: pd.Series, y_val: pd.Series, y_test: pd.Series, target_task: str
) -> None:
    """Report target class imbalance (or target skew for regression) and handling strategy."""
    print("\n" + "=" * 78)
    print("STEP 8: TARGET CLASS IMBALANCE ANALYSIS & HANDLING STRATEGY")
    print("=" * 78)

    if target_task != "crowding":
        for name, y in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
            print(f"  {name:10s}: mean={y.mean():.2f}, median={y.median():.2f}, "
                  f"p95={y.quantile(0.95):.2f}, max={y.max():.2f}")
        print("\nRegression Recommendation:")
        print("  - Target is heavily right-skewed with many zeros. Consider Tweedie / Poisson loss "
              "or log1p(y) transform, and report MAE & RMSE against the 28-day same-hour baseline.")
        return

    for name, y in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())
        rate = pos / len(y) * 100
        ratio = neg / max(pos, 1)
        print(f"  {name:10s}: positives={pos:6,} / {len(y):9,} ({rate:.4f}%) | neg:pos = {ratio:,.1f}:1")

    train_pos = int((y_train == 1).sum())
    train_neg = int((y_train == 0).sum())
    spw = train_neg / max(train_pos, 1)

    print("\nRecommended Imbalance Handling (Fit on Train Only):")
    print(f"  1. Cost-sensitive learning: set `scale_pos_weight={spw:.1f}` (LightGBM/XGBoost) "
          "or `class_weight='balanced'` (LogisticRegression/RandomForest).")
    print("  2. Threshold tuning: optimize decision threshold on VALIDATION only (maximize F1 or "
          "recall at a target precision floor); NEVER tune thresholds on Test.")
    print("  3. Metrics: use PR-AUC (Average Precision), Precision, Recall, and F1 — "
          "never Accuracy (predicting all zeros already gives >99.6% accuracy!).")
    print("  4. Avoid naive SMOTE across time-series lags (creates synthetic non-chronological rows); "
          "if resampling, prefer mild random undersampling of majority class on Train only.")


# =============================================================================
# STEP 9: BEFORE / AFTER REPORT & REMAINING RISKS
# =============================================================================
def step9_before_after_report(
    raw_stats: Dict[str, object],
    X_train_t: np.ndarray,
    X_val_t: np.ndarray,
    X_test_t: np.ndarray,
    feature_names: np.ndarray,
    dropped_reasons: List[Tuple[str, str]],
) -> None:
    """Print concise before/after cleaning summary and remaining project risks."""
    print("\n" + "=" * 78)
    print("STEP 9: BEFORE / AFTER CLEANING REPORT & REMAINING RISKS")
    print("=" * 78)

    total_clean_rows = X_train_t.shape[0] + X_val_t.shape[0] + X_test_t.shape[0]
    missing_after = int(np.isnan(X_train_t).sum() + np.isnan(X_val_t).sum() + np.isnan(X_test_t).sum())

    report = pd.DataFrame(
        [
            {"Metric": "Total Rows", "Before (Raw Parquet)": f"{raw_stats['raw_rows']:,}", "After (Eligible & Clean)": f"{total_clean_rows:,}"},
            {"Metric": "Columns / Features", "Before (Raw Parquet)": str(raw_stats["raw_cols"]), "After (Eligible & Clean)": f"{len(feature_names)} (encoded + missing flags)"},
            {"Metric": "Total Missing Cells", "Before (Raw Parquet)": f"{raw_stats['raw_total_missing']:,}", "After (Eligible & Clean)": f"{missing_after:,}"},
            {"Metric": "Exact Duplicate Rows", "Before (Raw Parquet)": f"{raw_stats['exact_dups']:,}", "After (Eligible & Clean)": "0"},
            {"Metric": "Dropped Leakage/ID Cols", "Before (Raw Parquet)": "Present", "After (Eligible & Clean)": f"{len(dropped_reasons)} removed"},
            {"Metric": "Train / Val / Test Rows", "Before (Raw Parquet)": "Unsplit", "After (Eligible & Clean)": f"{X_train_t.shape[0]:,} / {X_val_t.shape[0]:,} / {X_test_t.shape[0]:,}"},
        ]
    )
    print(report.to_string(index=False))

    print("\nRemaining Risks to Watch During Modeling:")
    print("  1. Proxy Gap (Served vs. Unmet Demand): APC only counts passengers who boarded; "
          "occupancy >= 85% is a proxy for left-behind demand, not a direct queue count.")
    print("  2. Severe Seasonality & Distribution Shift: CyRide serves Iowa State University (Ames, IA); "
          "summer crowding drops drastically while semester/winter test crowding is ~2x higher than train.")
    print("  3. Upstream Capping of >100% Occupancy: Above-capacity sensor readings were excluded upstream, "
          "so extreme crush-load events may be underrepresented.")
    print("  4. Feed-Boundary Lag Resets: Historical lag features reset across GTFS schedule feed changes, "
          "driving missingness in `boardings_lag_*` and `occupancy_lag_*` (mitigated via missing flags).")
    print("  5. Geographic Transferability: Model trained on US campus bus patterns requires local pilot "
          "recalibration and waiting-passenger sensors before deployment elsewhere.")


# =============================================================================
# MAIN PIPELINE RUNNER
# =============================================================================
def run_pipeline(input_path: str, output_dir: str, target_task: str = "crowding") -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(input_path)
    raw_stats = step1_inspect(raw_df)

    df_reduced, meta_df, dropped_reasons = step2_deduplicate_and_drop(raw_df, target_task=target_task)
    df_clean, _ = step3_fix_types_and_clean_text(df_reduced, meta_df, target_task=target_task)

    # Split chronologically BEFORE fitting imputers, cappers, encoders, or scalers
    train_df, val_df, test_df = step7_time_split(df_clean)

    # Outlier audit on train split + diagnostic plot
    plot_path = out_dir / "cyride_outlier_diagnostics.png"
    step5_check_outliers(train_df, plot_path=plot_path)

    # Fit preprocessing strictly on X_train
    print("\n" + "=" * 78)
    print("STEPS 4 & 6: FITTING IMPUTATION, ENCODING & SCALING PIPELINE (TRAIN ONLY)")
    print("=" * 78)
    target_col, _ = TARGET_MAP[target_task]
    preprocessor, feature_cols = build_preprocessing_pipeline()

    for part in (train_df, val_df, test_df):
        for bcol in ["is_weekend", "is_peak_period"]:
            part[bcol] = part[bcol].astype("float32")

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    out_feature_names = preprocessor.get_feature_names_out()

    print(f"Fitted ColumnTransformer on X_train ({X_train.shape[0]:,} rows).")
    print(f"Transformed shapes -> Train: {X_train_t.shape}, Val: {X_val_t.shape}, Test: {X_test_t.shape}")
    print(f"Missing indicator flags added: {sum('missing_flags__' in f for f in out_feature_names)}")

    step8_check_imbalance(y_train, y_val, y_test, target_task=target_task)
    step9_before_after_report(
        raw_stats=raw_stats,
        X_train_t=X_train_t,
        X_val_t=X_val_t,
        X_test_t=X_test_t,
        feature_names=out_feature_names,
        dropped_reasons=dropped_reasons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CyRide Data Cleaning & Preprocessing Pipeline")
    parser.add_argument(
        "--input-path",
        type=str,
        default="downloads/",
        help="Path to a folder of ml_features_*.parquet files OR a single CSV/Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/file_generation/ttl=63d/output",
        help="Directory to save outlier diagnostic plots.",
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["crowding", "boardings", "occupancy"],
        default="crowding",
        help="Target task ('crowding' for >=85% classification, 'boardings' for hourly regression).",
    )
    args = parser.parse_args()
    run_pipeline(input_path=args.input_path, output_dir=args.output_dir, target_task=args.target)
