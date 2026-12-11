# CyRide Smart Transit Analytics & Edge Passenger Monitoring

**Team QUANTIX** — WFEO World Engineering Day Hackathon 2027, Challenge 3: *Smart, Digital and Data-Driven Transport*

Case study: the **CyRide public bus network** in Ames, Iowa, USA (October 2021 – March 2023).

[Live dashboard](http://16.178.83.181/) · [Pitch video](https://drive.google.com/file/d/1UwMCpI7_XPALMDD56cfC4EoGJWAg6X2m/view) · [Project files on Google Drive](https://drive.google.com/drive/folders/1HxM58p2BRwP9-Y-3cJd6Yst4U-1n2bYh) · [Raw CyRide data](https://drive.google.com/drive/folders/1Xhvu00LDzwYDx7O99JUsKNc98I-eiPa5)

## The problem

Network-wide occupancy averages hide the places where buses actually fail. Across 3.05M stop-hours of CyRide data, an hour at 85% occupancy or more happens in only about 0.4% of cases, but those hours cluster hard around university hubs at peak times. Automatic Passenger Counting (APC) also only sees passengers who get on the bus, so a queue left behind at a terminal is invisible to the operator.

The project turns 18 months of real APC and GTFS data into two forecasting models, a dispatch dashboard that ranks crowding hotspots, and a low-cost edge counter that measures the waiting queue the APC cannot see.

## The four layers

1. **Data pipeline.** 9.3M raw APC records and three GTFS feeds were audited, deduplicated, joined and aggregated into 3,585,157 hourly route-stop records, with a strict chronological split and a predictor allowlist so no future information leaks into the features.
2. **Machine learning.** A crowding-risk classifier (`target_high_crowding`, ≥85% occupancy) and an hourly boardings forecaster (`target_recorded_boardings`), both trained on gradient boosting and evaluated out of time on Jan–Mar 2023.
3. **Dispatch dashboard.** A FastAPI backend serving model outputs to a Bootstrap/Chart.js front end, deployed on AWS EC2: full-dataset KPIs, 24-hour demand and risk profiles, a Top-100 hotspot list, SHAP inspection, and a capacity-relief planner that recomputes load per bus when trips are added.
4. **Edge passenger counter.** An ESP32-S3 unit that tracks waiting-area occupancy (`Q = Entries − accepted Exits`) for enclosed terminals and BRT shelters, simulated in Proteus (MicroPython) and Wokwi (C++), with a **$66 USD** bill of materials and about **$32/year** of maintenance. The sensor-to-cloud link (`POST /sensor-readings`) is specified but not yet built; that is Phase 2.

## Results

Test period: January–March 2023, never seen during training or tuning.

| Task | Model | Test result |
|---|---|---|
| Crowding risk (≥85% occupancy) | GBDT blend: 0.2 × LightGBM + 0.8 × XGBoost | **PR-AUC 0.1858** (45.3× the 0.0041 no-skill rate), **ROC-AUC 0.9611**, recall 36.7%, precision 18.6% |
| Hourly boardings | LightGBM with Tweedie loss (p = 1.3) | **MAE 0.954** passengers/hour, **23.9% lower** than the 28-day historical average (1.253); RMSE 3.371, 36.1% lower |

Crowding is rare (about 0.4% of test rows), so precision and recall matter more than accuracy: at the tuned threshold the model flags 0.81% of all hours and catches 770 of the 2,098 real crowding hours. That is useful for ranking hotspots and deciding where to send extra capacity; it is not a stand-alone alarm.

On the demo case (Route 900 "11 Cherry", stop 5108905, 12:00), moving from 2 to 3 trips per hour cuts the modelled load per bus from 5.47 to 3.65 passengers, a 33% reduction.

## Repository layout

```
backend/      FastAPI server (serves the API and the dashboard)
frontend/     Dashboard UI (Bootstrap + Chart.js)
notebooks/    The two executed modelling notebooks
scripts/      Data cleaning and feature engineering pipeline
results/      Model comparison tables, metadata, SHAP and PR-curve plots, Top-100 hotspots
docs/         Data engineering handover, dataset notes, ML handover, data audit CSVs,
              dashboard evidence, pitch deck
prototype/    ESP32-S3 counter firmware, the Arduino/Proteus sketch, and the technical report
```

## Running it

Backend and dashboard:

```bash
pip install -r requirements.txt
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/dashboard`. The API docs are at `/docs`.

The backend reads two prediction files that are too large to commit here:

```
ml_results/outputs_crowding/test_crowding_predictions.parquet
ml_results/outputs_boardings/test_boardings_predictions.parquet
```

Download them from the [project Drive folder](https://drive.google.com/drive/folders/1HxM58p2BRwP9-Y-3cJd6Yst4U-1n2bYh) and put them at those paths before starting the server.

Notebooks: both were run on Kaggle and read their inputs from `/kaggle/input/wfeo-data-cleaned-v2/ml/`. To rerun them elsewhere, point that path at the `ml/` folder of the cleaned dataset and install `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `shap` and `matplotlib`.

Prototype: `prototype/esp32_proteus_micropython.py` is the MicroPython firmware simulated in Proteus, `prototype/proteus_arduino_uno.ino` is the earlier Arduino Uno sketch, and the Wokwi simulation is public at <https://wokwi.com/projects/482843304607246337>. The technical report is `prototype/smart_passenger_monitor_report.pdf`.

## Data

The datasets are not in this repo (about 113 MB of Parquet).

- **Raw source:** CyRide APC records and GTFS feeds, October 2021 – March 2023, from the public CyRide / Iowa State open data release (CC0), mirrored in [this Drive folder](https://drive.google.com/drive/folders/1Xhvu00LDzwYDx7O99JUsKNc98I-eiPa5).
- **Cleaned hourly dataset and trained models:** [project Drive folder](https://drive.google.com/drive/folders/1HxM58p2BRwP9-Y-3cJd6Yst4U-1n2bYh), which holds the 18 monthly `ml_features_*.parquet` files, the dashboard Parquet files, the trained models (`.joblib`, `.json`, `.cbm`) and the test predictions.

Splits: train Oct 2021 – Sep 2022, validation Oct – Dec 2022, test Jan – Mar 2023.

## Team

- **Mohamed Saeed** — machine learning, project write-up, on-camera presenter
- **Thato Maelane** — data engineering and the ESP32-S3 counter firmware
- **Mohamed Mobasher** — backend and AWS deployment

## Limitations

Recorded boardings are served demand, not the number of people who wanted to travel, so unmet demand is estimated rather than measured. Missing APC observations are treated as missing, not as zero demand. The 85% crowding threshold and the two-hour reporting buffer are project assumptions, not operator standards. The hardware was verified in simulation only; there has been no field trial against a manual count yet. The architecture is city-agnostic, but the models would need retraining and validation on another network's data.
