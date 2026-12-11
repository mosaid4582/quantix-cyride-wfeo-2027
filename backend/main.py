from pathlib import Path
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(
    title="CyRide Smart Transit Analytics API",
    description="Backend API for crowding hotspots, hourly risk & demand analytics, ML benchmarks, and dispatch capacity planning.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_project_root() -> Path:
    candidates = [
        Path(__file__).resolve().parent.parent,
        Path("/content/project_root"),
        Path(".").resolve(),
    ]
    for candidate in candidates:
        if (candidate / "ml_results").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


BASE_DIR = _resolve_project_root()
ML_RESULTS_DIR = BASE_DIR / "ml_results"
FRONTEND_DIR = BASE_DIR / "frontend"

HOTSPOTS_PATH = ML_RESULTS_DIR / "outputs_crowding" / "top_100_crowding_hotspots.csv"
CROWDING_PRED_PATH = ML_RESULTS_DIR / "outputs_crowding" / "test_crowding_predictions.parquet"
BOARDINGS_PRED_PATH = ML_RESULTS_DIR / "outputs_boardings" / "test_boardings_predictions.parquet"
CROWDING_BENCHMARK_PATH = ML_RESULTS_DIR / "outputs_crowding" / "model_comparison_crowding.csv"
BOARDINGS_BENCHMARK_PATH = ML_RESULTS_DIR / "outputs_boardings" / "model_comparison_boardings.csv"
CROWDING_META_PATH = ML_RESULTS_DIR / "outputs_crowding" / "crowding_model_metadata.json"
BOARDINGS_META_PATH = ML_RESULTS_DIR / "outputs_boardings" / "boardings_model_metadata.json"

if ML_RESULTS_DIR.exists():
    app.mount("/ml-assets", StaticFiles(directory=str(ML_RESULTS_DIR)), name="ml-assets")

_cache: Dict[str, Any] = {}


def _load_dataframe(cache_key: str, path: Path, kind: str) -> pd.DataFrame:
    if cache_key in _cache:
        return _cache[cache_key]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Required dataset not found: {path.name}")

    df = pd.read_csv(path) if kind == "csv" else pd.read_parquet(path)
    df = df.replace({np.nan: None})

    for col in ("route_id", "stop_id", "route_name"):
        if col in df.columns:
            df[col] = df[col].astype(str)

    if "hour_start" in df.columns:
        df["hour_start"] = pd.to_datetime(df["hour_start"])

    _cache[cache_key] = df
    return df


def _load_json(cache_key: str, path: Path) -> Dict[str, Any]:
    if cache_key in _cache:
        return _cache[cache_key]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Metadata file not found: {path.name}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    _cache[cache_key] = data
    return data


def get_hotspots_df() -> pd.DataFrame:
    return _load_dataframe("hotspots", HOTSPOTS_PATH, "csv")


def get_crowding_df() -> pd.DataFrame:
    return _load_dataframe("crowding", CROWDING_PRED_PATH, "parquet")


def get_boardings_df() -> pd.DataFrame:
    return _load_dataframe("boardings", BOARDINGS_PRED_PATH, "parquet")


def _apply_filters(
    df: pd.DataFrame,
    route: Optional[str],
    stop: Optional[str],
    hour: Optional[float],
    limit: int,
) -> pd.DataFrame:
    filtered = df
    if route:
        filtered = filtered[filtered["route_id"] == route]
    if stop:
        filtered = filtered[filtered["stop_id"] == stop]
    if hour is not None:
        filtered = filtered[filtered["local_hour"] == hour]

    if "hour_start" in filtered.columns:
        filtered = filtered.sort_values(["hour_start", "route_id", "stop_id"], kind="mergesort")

    filtered = filtered.head(limit).copy()
    if "hour_start" in filtered.columns:
        filtered["hour_start"] = filtered["hour_start"].dt.strftime("%Y-%m-%d %H:%M")
    return filtered


class DispatchReliefRequest(BaseModel):
    route_id: str
    stop_id: str
    local_hour: float = Field(..., ge=0, le=23)
    baseline_trips_per_hour: float = Field(2.0, ge=0.5, le=20.0)
    extra_trips_per_hour: float = Field(1.0, ge=0.5, le=10.0)


@app.get("/")
def read_root() -> Dict[str, str]:
    return {
        "status": "online",
        "message": "CyRide Smart Transit Analytics API is operational",
        "dashboard_url": "/dashboard",
        "docs_url": "/docs",
    }


@app.get("/dashboard")
def serve_dashboard():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard frontend/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/hotspots")
def get_hotspots() -> List[Dict[str, Any]]:
    """Return the top 100 crowding hotspots ranked by mean predicted risk score."""
    try:
        df = get_hotspots_df()
        return df.to_dict(orient="records")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/crowding-predictions")
def get_crowding_predictions(
    route: Optional[str] = Query(None, description="Filter by Route ID"),
    stop: Optional[str] = Query(None, description="Filter by Stop ID"),
    hour: Optional[float] = Query(None, ge=0, le=23, description="Filter by Local Hour (0-23)"),
    limit: int = Query(500, ge=1, le=5000, description="Max records returned"),
) -> List[Dict[str, Any]]:
    """Return chronologically sorted hourly crowding risk predictions."""
    try:
        df = get_crowding_df()
        filtered = _apply_filters(df, route, stop, hour, limit)
        return filtered.to_dict(orient="records")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/boardings-forecast")
def get_boardings_forecast(
    route: Optional[str] = Query(None, description="Filter by Route ID"),
    stop: Optional[str] = Query(None, description="Filter by Stop ID"),
    hour: Optional[float] = Query(None, ge=0, le=23, description="Filter by Local Hour (0-23)"),
    limit: int = Query(500, ge=1, le=5000, description="Max records returned"),
) -> List[Dict[str, Any]]:
    """Return chronologically sorted actual vs predicted hourly passenger boardings."""
    try:
        df = get_boardings_df()
        filtered = _apply_filters(df, route, stop, hour, limit)
        return filtered.to_dict(orient="records")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/hourly-profile")
def get_hourly_profile(
    route: Optional[str] = Query(None, description="Filter by Route ID"),
    stop: Optional[str] = Query(None, description="Filter by Stop ID"),
) -> Dict[str, Any]:
    """Return 24-hour (0-23) aggregated crowding risk and boardings demand profiles."""
    try:
        df_c = get_crowding_df()
        df_b = get_boardings_df()

        if route:
            df_c = df_c[df_c["route_id"] == route]
            df_b = df_b[df_b["route_id"] == route]
        if stop:
            df_c = df_c[df_c["stop_id"] == stop]
            df_b = df_b[df_b["stop_id"] == stop]

        crowding_by_hour = (
            df_c.groupby("local_hour", as_index=False)
            .agg(
                observations=("crowding_risk_score", "count"),
                mean_risk_score=("crowding_risk_score", "mean"),
                predicted_alerts=("predicted_alert", "sum"),
                actual_crowding_hours=("actual_high_crowding", "sum"),
            )
            .sort_values("local_hour")
        )

        boardings_by_hour = (
            df_b.groupby("local_hour", as_index=False)
            .agg(
                observations=("actual_boardings", "count"),
                mean_actual_boardings=("actual_boardings", "mean"),
                mean_predicted_boardings=("predicted_boardings", "mean"),
                total_actual_boardings=("actual_boardings", "sum"),
                total_predicted_boardings=("predicted_boardings", "sum"),
            )
            .sort_values("local_hour")
        )

        return {
            "crowding_hourly": crowding_by_hour.to_dict(orient="records"),
            "boardings_hourly": boardings_by_hour.to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/overview-stats")
def get_overview_stats() -> Dict[str, Any]:
    """Return full-test-set KPIs, 24-hour trends, alert breakdown, and top routes."""
    if "overview_stats" in _cache:
        return _cache["overview_stats"]

    try:
        hotspots = get_hotspots_df()
        df_c = get_crowding_df()
        df_b = get_boardings_df()
        meta_c = _load_json("crowding_meta", CROWDING_META_PATH)

        total_c = int(len(df_c))
        total_b = int(len(df_b))
        alerts = int((df_c["predicted_alert"] == 1).sum())
        normal = total_c - alerts
        actual_crowding = int((df_c["actual_high_crowding"] == 1).sum())
        true_positives = int(((df_c["predicted_alert"] == 1) & (df_c["actual_high_crowding"] == 1)).sum())
        false_positives = alerts - true_positives
        false_negatives = actual_crowding - true_positives

        hourly_c = (
            df_c.groupby("local_hour", as_index=False)
            .agg(
                observations=("crowding_risk_score", "count"),
                mean_risk_score=("crowding_risk_score", "mean"),
                predicted_alerts=("predicted_alert", "sum"),
                actual_crowding_hours=("actual_high_crowding", "sum"),
            )
            .sort_values("local_hour")
        )
        hourly_b = (
            df_b.groupby("local_hour", as_index=False)
            .agg(
                mean_actual_boardings=("actual_boardings", "mean"),
                mean_predicted_boardings=("predicted_boardings", "mean"),
            )
            .sort_values("local_hour")
        )
        hourly_merged = pd.merge(hourly_c, hourly_b, on="local_hour", how="outer").sort_values("local_hour")
        hourly_merged = hourly_merged.replace({np.nan: None})

        top_routes = (
            df_c.groupby(["route_id", "route_name"], as_index=False)
            .agg(
                observations=("crowding_risk_score", "count"),
                mean_risk_score=("crowding_risk_score", "mean"),
                predicted_alerts=("predicted_alert", "sum"),
                actual_crowding_hours=("actual_high_crowding", "sum"),
            )
            .sort_values(["predicted_alerts", "mean_risk_score"], ascending=[False, False])
            .head(10)
        )

        payload = {
            "total_hotspots": int(len(hotspots)),
            "total_crowding_observations": total_c,
            "total_boardings_observations": total_b,
            "mean_risk_score": float(df_c["crowding_risk_score"].mean()),
            "predicted_alerts": alerts,
            "normal_hours": normal,
            "flagged_rate_pct": round(100.0 * alerts / max(total_c, 1), 2),
            "actual_crowding_events": actual_crowding,
            "true_positives_caught": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "decision_threshold": float(meta_c.get("decision_threshold", 0.0)),
            "date_range": {
                "start": df_c["hour_start"].min().strftime("%Y-%m-%d"),
                "end": df_c["hour_start"].max().strftime("%Y-%m-%d"),
            },
            "hourly_trend": hourly_merged.to_dict(orient="records"),
            "top_routes": top_routes.to_dict(orient="records"),
        }
        _cache["overview_stats"] = payload
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/meta-options")
def get_meta_options(route: Optional[str] = Query(None, description="Optional route_id to narrow stops")) -> Dict[str, Any]:
    """Return unique route IDs with human-readable names and stop IDs across datasets."""
    try:
        df_c = get_crowding_df()
        df_b = get_boardings_df()

        routes_df = (
            pd.concat(
                [
                    df_c[["route_id", "route_name"]].drop_duplicates(),
                    df_b[["route_id", "route_name"]].drop_duplicates(),
                ],
                ignore_index=True,
            )
            .drop_duplicates(subset=["route_id"])
            .sort_values("route_id")
        )

        if route:
            stops_c = df_c.loc[df_c["route_id"] == route, "stop_id"]
            stops_b = df_b.loc[df_b["route_id"] == route, "stop_id"]
        else:
            stops_c = df_c["stop_id"]
            stops_b = df_b["stop_id"]

        stops = sorted(set(stops_c.tolist()) | set(stops_b.tolist()))
        return {
            "routes": routes_df.to_dict(orient="records"),
            "stops": stops,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/model-benchmarks")
def get_model_benchmarks() -> Dict[str, Any]:
    """Return exported validation/test benchmarks and model metadata for both ML tasks."""
    try:
        crowding_df = _load_dataframe("crowding_bench", CROWDING_BENCHMARK_PATH, "csv")
        boardings_df = _load_dataframe("boardings_bench", BOARDINGS_BENCHMARK_PATH, "csv")
        crowding_meta = _load_json("crowding_meta", CROWDING_META_PATH)
        boardings_meta = _load_json("boardings_meta", BOARDINGS_META_PATH)
        return {
            "crowding_comparison": crowding_df.to_dict(orient="records"),
            "boardings_comparison": boardings_df.to_dict(orient="records"),
            "crowding_metadata": crowding_meta,
            "boardings_metadata": boardings_meta,
            "assets": {
                "pr_curves": "/ml-assets/outputs_crowding/test_pr_curves.png",
                "shap_summary": "/ml-assets/outputs_crowding/shap_summary_crowding.png",
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/dispatch-relief")
def estimate_dispatch_relief(req: DispatchReliefRequest) -> Dict[str, Any]:
    """Compute arithmetic schedule-capacity relief for a selected route, stop, and hour."""
    try:
        df_c = get_crowding_df()
        df_b = get_boardings_df()

        mask_c = (df_c["route_id"] == req.route_id) & (df_c["stop_id"] == req.stop_id) & (df_c["local_hour"] == req.local_hour)
        mask_b = (df_b["route_id"] == req.route_id) & (df_b["stop_id"] == req.stop_id) & (df_b["local_hour"] == req.local_hour)

        sub_c = df_c[mask_c]
        sub_b = df_b[mask_b]

        if sub_c.empty and sub_b.empty:
            raise HTTPException(status_code=404, detail="No test observations found for this route/stop/hour combination.")

        route_name = (
            str(sub_c["route_name"].iloc[0])
            if not sub_c.empty
            else str(sub_b["route_name"].iloc[0])
        )
        hours_observed = int(len(sub_c)) if not sub_c.empty else int(len(sub_b))
        mean_risk = float(sub_c["crowding_risk_score"].mean()) if not sub_c.empty else 0.0
        predicted_alerts = int(sub_c["predicted_alert"].sum()) if not sub_c.empty else 0
        actual_crowding = int(sub_c["actual_high_crowding"].sum()) if not sub_c.empty else 0
        mean_pred_boardings = float(sub_b["predicted_boardings"].mean()) if not sub_b.empty else 0.0
        mean_actual_boardings = float(sub_b["actual_boardings"].mean()) if not sub_b.empty else 0.0

        new_trips = req.baseline_trips_per_hour + req.extra_trips_per_hour
        headway_before_min = round(60.0 / req.baseline_trips_per_hour, 1)
        headway_after_min = round(60.0 / new_trips, 1)
        per_trip_before = round(mean_pred_boardings / req.baseline_trips_per_hour, 2)
        per_trip_after = round(mean_pred_boardings / new_trips, 2)
        load_reduction_pct = round((1.0 - (req.baseline_trips_per_hour / new_trips)) * 100.0, 1)

        return {
            "route_id": req.route_id,
            "route_name": route_name,
            "stop_id": req.stop_id,
            "local_hour": req.local_hour,
            "hours_observed": hours_observed,
            "mean_risk_score": round(mean_risk, 4),
            "predicted_alerts": predicted_alerts,
            "actual_crowding_hours": actual_crowding,
            "mean_predicted_boardings_per_hour": round(mean_pred_boardings, 2),
            "mean_actual_boardings_per_hour": round(mean_actual_boardings, 2),
            "baseline_trips_per_hour": req.baseline_trips_per_hour,
            "proposed_trips_per_hour": new_trips,
            "headway_before_min": headway_before_min,
            "headway_after_min": headway_after_min,
            "estimated_boardings_per_trip_before": per_trip_before,
            "estimated_boardings_per_trip_after": per_trip_after,
            "per_vehicle_load_reduction_pct": load_reduction_pct,
            "note": "Schedule-capacity arithmetic computed from observed ML predictions; does not re-score raw occupancy lag features.",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
