import pandas as pd
import io
import numpy as np
from scipy import stats
from preprocessing.structured_validation import convert_data_types


# ============================================================
# NUMERICAL IMPUTATION RECOMMENDATION
# ============================================================
def recommend_numerical_imputation(df):
    recs, reasons = {}, {}
    numeric_cols = df.select_dtypes(include=["number"]).columns

    for col in numeric_cols:
        missing_ratio = df[col].isnull().mean()
        if missing_ratio == 0:
            continue
        non_null_series = df[col].dropna()
        if non_null_series.empty:
            continue

        skew = non_null_series.skew()
        can_use_regression = len(numeric_cols) > 1

        if missing_ratio < 0.05:
            method, reason = "median", "Very low missing; median is stable and robust."
        elif missing_ratio < 0.20 and abs(skew) < 1:
            method, reason = "mean", "Moderate missing and near-normal distribution."
        elif missing_ratio < 0.30 and can_use_regression:
            method, reason = "regression", "Moderate missing; regression can leverage relationships."
        elif missing_ratio < 0.50:
            method, reason = "knn", "Complex distribution; KNN preserves local structure."
        elif missing_ratio < 0.70:
            method, reason = "mice", "High missing; iterative imputation recommended."
        else:
            method, reason = "drop_or_random_forest", "Extremely high missing; consider dropping or model-based fill."

        recs[col], reasons[col] = method, reason

    return recs, reasons


# ============================================================
# CATEGORICAL IMPUTATION RECOMMENDATION
# ============================================================
def recommend_categorical_imputation(df):
    recs, reasons = {}, {}
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    for col in cat_cols:
        missing_ratio = df[col].isnull().mean()
        unique_count = df[col].nunique()
        if missing_ratio == 0:
            continue

        if missing_ratio < 0.05:
            method, reason = "mode", "Very low missing; mode is sufficient."
        elif missing_ratio < 0.30:
            method, reason = "group_mode", "Grouped distribution likely; group-based imputation recommended."
        elif unique_count > 50:
            method, reason = "unknown", "High cardinality; safer to introduce Unknown class."
        elif missing_ratio < 0.60:
            method, reason = "random_forest", "Model-based approach recommended."
        else:
            method, reason = "drop_column", "Too many missing values."

        recs[col], reasons[col] = method, reason

    return recs, reasons


# ============================================================
# DATETIME IMPUTATION RECOMMENDATION
# ============================================================
def recommend_datetime_imputation(df):
    recs, reasons = {}, {}
    datetime_cols = df.select_dtypes(include=[np.datetime64]).columns

    for col in datetime_cols:
        missing_ratio = df[col].isnull().mean()
        if missing_ratio == 0:
            continue
        if df[col].is_monotonic_increasing:
            method, reason = "forward_fill", "Sequential time data; forward fill maintains continuity."
        else:
            method, reason = "median_or_drop", "Non-sequential timestamps; median or drop recommended."
        recs[col], reasons[col] = method, reason

    return recs, reasons


# ============================================================
# OUTLIER DETECTION + METHOD RECOMMENDATION
# ============================================================
def detect_outliers(df):
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.empty:
        return {"outlier_count": {}, "outlier_ratio": {}, "method_recommendation": {}}

    # Remove zero-variance columns to avoid z-score issues
    numeric_df = numeric_df.loc[:, numeric_df.std() > 1e-8]
    if numeric_df.empty:
        return {"outlier_count": {}, "outlier_ratio": {}, "method_recommendation": {}}

    z_scores = np.abs(stats.zscore(numeric_df, nan_policy="omit"))
    outlier_mask = z_scores > 3
    outlier_counts = outlier_mask.sum().to_dict()
    total = len(numeric_df)
    outlier_ratio = {col: (count / total) for col, count in outlier_counts.items()}

    method_recommendation = {}
    for col, ratio in outlier_ratio.items():
        if ratio == 0:
            method_recommendation[col] = "none"
        elif ratio < 0.01:
            method_recommendation[col] = "zscore"
        elif ratio < 0.05:
            method_recommendation[col] = "iqr"
        elif ratio < 0.15:
            method_recommendation[col] = "winsorize"
        else:
            method_recommendation[col] = "isolation_forest"

    return {
        "outlier_count": outlier_counts,
        "outlier_ratio": outlier_ratio,
        "method_recommendation": method_recommendation,
    }


# ============================================================
# ENCODING RECOMMENDATION
# ============================================================
def recommend_encoding(df):
    recs = {}
    for col in df.select_dtypes(include=["object", "category"]).columns:
        unique_count = df[col].nunique()
        value_counts = df[col].value_counts()
        rare_categories = value_counts[value_counts < 5].index
        rare_ratio = df[col].isin(rare_categories).mean()

        if unique_count <= 2:
            recs[col] = "binary"
        elif rare_ratio > 0.5:
            recs[col] = "frequency"
        elif unique_count <= 10:
            recs[col] = "one_hot"
        elif unique_count <= 30:
            recs[col] = "ordinal"
        else:
            recs[col] = "frequency"

    return recs


# ============================================================
# SCALING RECOMMENDATION
# ============================================================
def recommend_scaling(df):
    recs = {}
    for col in df.select_dtypes(include=["number"]).columns:
        series = df[col].dropna()
        if series.empty:
            continue
        skew = series.skew()
        range_val = float(series.max()) - float(series.min())

        if abs(skew) > 2:
            recs[col] = "robust"
        elif range_val > 1000:
            recs[col] = "standard"
        else:
            recs[col] = "minmax"

    return recs


# ============================================================
# FULL ANALYSIS ENTRYPOINT
# ============================================================
async def analyze_structured(file):
    """
    Analyze a structured dataset and return preprocessing recommendations.

    Returns:
        - dataset info (shape, missing%)
        - imputation, encoding, scaling, outlier recommendations with reasoning
        - data sample (first 5 rows)
    """
    contents = await file.read()
    filename = file.filename.lower()

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif filename.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(contents))
        elif filename.endswith(".json"):
            df = pd.read_json(io.BytesIO(contents))
        else:
            return {"error": "Unsupported format. Use CSV, Excel, or JSON."}
    except Exception as e:
        return {"error": f"Failed to read file: {str(e)}"}

    df = convert_data_types(df)

    info = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_columns": list(df.columns[df.isnull().any()]),
        "total_cells": df.shape[0] * df.shape[1],
        "missing_percentage": float(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]))
        if (df.shape[0] * df.shape[1]) > 0 else 0.0,
    }

    num_rec, num_reason = recommend_numerical_imputation(df)
    cat_rec, cat_reason = recommend_categorical_imputation(df)
    date_rec, date_reason = recommend_datetime_imputation(df)
    enc_rec = recommend_encoding(df)
    scale_rec = recommend_scaling(df)
    outliers = detect_outliers(df)

    return {
        "status": "analysis_complete",
        "info": info,
        "recommendations": {
            "missing_values": {
                "numerical": num_rec,
                "categorical": cat_rec,
                "datetime": date_rec,
            },
            "encoding": enc_rec,
            "scaling": scale_rec,
            "outliers": outliers,
        },
        "reasoning": {**num_reason, **cat_reason, **date_reason},
        "data_sample": df.head(5).to_dict(orient="records"),
    }