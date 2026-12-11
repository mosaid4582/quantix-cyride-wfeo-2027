CyRide ML Modeling Results & Team Handover
Project: World Engineering Day Hackathon 2027 — Challenge 3: Smart, Digital and Data-Driven Transport
Case Study: CyRide Public Bus Network, Ames, Iowa, USA (Oct 2021 – Mar 2023)
Validation Protocol: Strict chronological split (train: Oct 2021–Sep 2022, validation: Oct–Dec 2022, test: Jan–Mar 2023) with zero data leakage.
1. Task A — Peak-Hour Crowding Risk Classification (target_high_crowding, >=85% occupancy)
* Eligible rows: 3,055,001 (positive rate: 0.192% train, 0.283% validation, 0.410% test).
* Selected Model: GBDT_Blend (0.2 * LightGBM + 0.8 * XGBoost), tuned on Validation PR-AUC only.
* Decision Threshold: 0.0758 (selected on Validation).
* Test Performance (Jan–Mar 2023):
   * PR-AUC: 0.1858 (+86.5% over LogisticRegression baseline 0.0996, 45.3x over no-skill 0.0041)
   * ROC-AUC: 0.9611
   * Recall / Precision / F1: 36.7% / 18.6% / 0.2470 (770 True Positives caught out of 2,098 crowding hours, flagging only 0.81% of all hours)
* Top SHAP Drivers: occ_mean_lag, stop_id, occ_max_lag, route_id, scheduled_stop_visits, local_month, mean_scheduled_headway_minutes, hour_sin.
2. Task B — Hourly Boardings Forecasting (target_recorded_boardings)
* Eligible rows: 3,303,456.
* Selected Model: LightGBM_Tweedie (Validation MAE 0.9023) — closely matched by XGBoost_Tweedie.
* Test Performance (Jan–Mar 2023):
   * MAE: 0.954 passengers/hour (-23.9% vs 28-day historical average 1.253)
   * RMSE: 3.371 (-36.1% vs historical average 5.272)
   * Peak-Hour MAE: 1.048 passengers/hour (-24.8% vs historical average 1.393)
   * Key Insight: Tweedie loss (LightGBM_Tweedie, XGBoost_Tweedie) outperformed standard RMSE (CatBoost) due to zero-inflated, right-skewed hourly boarding counts.
3. Files Included in ml_results/
* 01_crowding_risk_modeling_final.ipynb — Executed crowding classification notebook with all outputs & diagnostics.
* 02_boardings_forecasting_final.ipynb — Executed hourly boardings forecasting notebook.
* model_comparison_crowding.csv & model_comparison_boardings.csv — Summary benchmark tables.
* test_pr_curves.png & shap_summary_crowding.png — Presentation-ready diagnostic charts.
* (Upload trained model binaries .joblib/.json/.cbm, metadata .json, and test_*_predictions.parquet / top_100_crowding_hotspots.csv from Kaggle /kaggle/working/ into this folder for Backend & Dashboard integration.)