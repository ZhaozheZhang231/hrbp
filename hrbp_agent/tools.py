import pandas as pd
import numpy as np
from pathlib import Path
from catboost import CatBoostRegressor
from joblib import load
from statsmodels.tsa.ar_model import AutoRegResults
from .data import CATEGORY_ROWS, COMPANY_ROWS, load_history, load_raw_data

GROUPS = {"all", *CATEGORY_ROWS}
METRICS = set(COMPANY_ROWS)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def get_data_overview():
    """Get available employee groups, metrics, dates and missing months."""
    data = load_history()
    expected = pd.date_range(data["month"].min(), data["month"].max(), freq="MS")
    missing = expected.difference(pd.DatetimeIndex(data["month"]))
    return {
        "start_month": data["month"].min().strftime("%Y-%m"),
        "cutoff_month": data["month"].max().strftime("%Y-%m"),
        "available_months": len(data),
        "missing_months": [
            month.strftime("%Y-%m") for month in missing
        ],
        "groups": sorted(GROUPS),
        "metrics": sorted(METRICS),
    }

def optional_number(value):
    return None if pd.isna(value) else float(value)

def analyze_history(group: str, metric: str, start_month: str = None, end_month: str = None):
    """Analyze historical monthly metrics within the latest 60-month window."""
    if group not in GROUPS:
        raise ValueError(f"Unsupported group: {group}")

    if metric not in METRICS:
        raise ValueError(f"Unsupported metric: {metric}")

    data = load_history()
    column = f"{group}_{metric}"
    series = data.set_index("month")[column].astype(float)

    monthly = series.to_frame("value")
    monthly["previous_month"] = series.shift(freq="MS")
    monthly["previous_year"] = series.shift(freq="12MS")
    monthly["mom_change"] = monthly["value"] - monthly["previous_month"]
    monthly["yoy_change"] = monthly["value"] - monthly["previous_year"]

    change_unit = "people"
    if metric == "turnover_rate":
        monthly["mom_change"] *= 100
        monthly["yoy_change"] *= 100
        change_unit = "percentage_points"

    if start_month is not None:
        start = pd.to_datetime(start_month, format="%Y-%m")
        monthly = monthly.loc[start:]

    if end_month is not None:
        end = pd.to_datetime(end_month, format="%Y-%m")
        monthly = monthly.loc[:end]

    if monthly.empty:
        raise ValueError(f"No data within the requested history window")

    rows = []
    for month, row in monthly.iterrows():
        rows.append({
            "month": month.strftime("%Y-%m"),
            "value": optional_number(row["value"]),
            "mom_change": optional_number(row["mom_change"]),
            "yoy_change": optional_number(row["yoy_change"]),
        })

    sources = data.loc[data["month"].isin(monthly.index), ["source_file", "source_sheet"]].drop_duplicates()

    return {
        "group": group,
        "metric": metric,
        "value_unit": "decimal_fraction" if metric == "turnover_rate" else "people",
        "change_unit": change_unit,
        "start_month": monthly.index.min().strftime("%Y-%m"),
        "end_month": monthly.index.max().strftime("%Y-%m"),
        "data_cutoff_month": data["month"].max().strftime("%Y-%m"),
        "observed_months": len(monthly),
        "missing_values": int(monthly["value"].isna().sum()),
        "mean": optional_number(monthly["value"].mean()),
        "minimum": optional_number(monthly["value"].min()),
        "maximum": optional_number(monthly["value"].max()),
        "monthly_data": rows,
        "sources": sources.to_dict(orient="records"),
    }

def predict_next_month(group: str, metric: str):
    """Predict next month. metric must be closing_headcount or turnover_rate."""
    if group not in GROUPS:
        raise ValueError(f"Unsupported group: {group}")
    if metric not in {"closing_headcount", "turnover_rate"}:
        raise ValueError(f"Unsupported metric: {metric}")

    data = load_raw_data().set_index("month").sort_index()

    months = pd.date_range(data.index.min(), data.index.max(), freq="MS")
    data = data.reindex(months)

    cutoff = data.index.max()
    prediction_month = cutoff + pd.DateOffset(months=1)
    target = f"{group}_{metric}"
    previous_value = data[target].iloc[-1]

    if pd.isna(previous_value):
        raise ValueError(f"Latest observed value is missing: {target}")

    model_family = "headcount" if metric == "closing_headcount" else "turnover_rate"
    directory = MODEL_DIR / model_family

    features = {}
    for base_metric in COMPANY_ROWS:
        column = f"{group}_{base_metric}"
        values = data[column].astype(float)

        features[f"{column}_lag1"] = values.iloc[-1]
        lag = 1
        if metric == "turnover_rate" and base_metric not in {"closing_headcount", "turnover_rate"}:
            lag = 3

        window = values.iloc[-(lag + 2):]
        window = window.iloc[:3]
        features[f"{column}_ma3"] = window.mean() if len(window) == 3 and window.notna().all() else np.nan
    headcounts = data[f"{group}_closing_headcount"]
    features[f"{group}_closing_headcount_change_lag1"] = headcounts.diff().iloc[-1]

    if metric == "turnover_rate" and group == "indirect_daily":
        model_path = directory / f"{group}_model.pkl"
        model = AutoRegResults.load(model_path)
        intercept, coefficient = model.params
        prediction = float(intercept + coefficient * previous_value)
        model_type = "AR(1)"
    else:
        is_catboost = (metric == "closing_headcount" and group != "leadership") or (metric == "turnover_rate" and group in {"all", "direct_daily", "exempt"})

        if is_catboost:
            model_path = directory / f"{group}_model.cbm"
            model = CatBoostRegressor()
            model.load_model(str(model_path))
            feature_names = model.feature_names_
            model_type = "CatBoost"
        else:
            model_path = directory / f"{group}_model.joblib"
            model = load(model_path)

            if metric == "closing_headcount":
                feature_names = ["leadership_closing_headcount_lag1"]
                model_type = "Previous-month baseline"
            else:
                feature_names = list(model.feature_names_in_)
                model_type = "StandardScaler + HuberRegressor"

        inputs = pd.DataFrame([{name: features[name] for name in feature_names}])
        if inputs.isna().any().any():
            missing = inputs.columns[inputs.isna().any()].tolist()
            raise ValueError(f"Insufficient history for features: {missing}")

        prediction = float(model.predict(inputs)[0])

        if metric == "closing_headcount" and group in {"direct_daily", "non_exempt", "exempt"}:
            prediction += float(previous_value)

    if not np.isfinite(prediction):
        raise ValueError("Model returned a non-finite prediction")

    return {
        "group": group,
        "metric": metric,
        "data_cutoff_month": cutoff.strftime("%Y-%m"),
        "prediction_month": prediction_month.strftime("%Y-%m"),
        "previous_actual": float(previous_value),
        "prediction": prediction,
        "change_from_previous": prediction - float(previous_value),
        "value_unit": "decimal_fraction" if metric == "turnover_rate" else "people",
        "model_type": model_type,
        "model_file": model_path.name,
    }