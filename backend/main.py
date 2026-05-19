from fastapi import FastAPI, UploadFile, File, Form, Request, APIRouter, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from typing import Optional, List, Dict, Any
import json
import io
import os
import uuid
import time
import math
import tempfile
import datetime
import pandas as pd
import numpy as np
from fpdf import FPDF
import plotly.express as px
from scipy import stats

from ingestion.structured_ingest import handle_structured_full
from ingestion.semistructured_ingest import handle_semistructured_data
from ingestion.unstructured_ingest import handle_unstructured_bulk_zip
from analysis.structured_analysis import analyze_structured


# =====================================================
# APP INITIALIZATION
# =====================================================
app = FastAPI(
    title="InsightHub API",
    description="AI-powered data preparation, cleaning, and ML recommendation platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# HELPERS
# =====================================================
def create_gender_state_trends(df, gender_col="Gender", state_col="State", target_col="Exam_Score"):
    """Generate bar charts showing average target value by Gender and State."""
    charts = {}
    if gender_col in df.columns and target_col in df.columns:
        gender_avg = df.groupby(gender_col)[target_col].mean().reset_index()
        fig = px.bar(gender_avg, x=gender_col, y=target_col, title=f"Average {target_col} by {gender_col}")
        charts["gender_chart"] = fig.to_image(format="png")
    if state_col in df.columns and target_col in df.columns:
        state_avg = df.groupby(state_col)[target_col].mean().reset_index()
        fig = px.bar(state_avg, x=state_col, y=target_col, title=f"Average {target_col} by {state_col}")
        charts["state_chart"] = fig.to_image(format="png")
    return charts


def generate_pdf_report(df, charts, metadata):
    """Generate a PDF report with dataset metadata and visualization charts."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "InsightHub Structured Data Report", ln=True, align="C")
    pdf.ln(10)
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 8, f"Filename: {metadata['filename']}", ln=True)
    pdf.cell(0, 8, f"Uploader: {metadata['uploader']}", ln=True)
    pdf.cell(0, 8, f"Rows: {metadata['rows']}", ln=True)
    pdf.cell(0, 8, f"Columns: {len(metadata['columns'])}", ln=True)
    pdf.cell(0, 8, f"Preprocessed Columns: {', '.join(metadata['columns'][:5])}...", ln=True)
    pdf.ln(10)
    for chart_name, chart_png in charts.items():
        pdf.image(io.BytesIO(chart_png), w=180)
        pdf.ln(5)
    pdf_buffer = io.BytesIO()
    pdf.output(pdf_buffer)
    pdf_buffer.seek(0)
    return pdf_buffer


# =====================================================
# ROUTES
# =====================================================
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/")
async def root():
    return {"message": "Welcome to InsightHub Data Ingestion API! 🚀"}


@app.post("/analyze/structured")
async def analyze_structured_endpoint(file: UploadFile, uploader: str = Form(...)):
    """Analyze a structured dataset and return preprocessing recommendations."""
    result = await analyze_structured(file)

    def clean_for_json(obj):
        if isinstance(obj, pd.DataFrame):
            return obj.replace([np.nan, np.inf, -np.inf], None).to_dict(orient="records")
        elif isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_for_json(v) for v in obj]
        elif isinstance(obj, (float, np.floating)):
            if np.isnan(obj) or np.isinf(obj):
                return None
        return obj

    return clean_for_json(result)


@app.post("/structured/custom")
async def ingest_structured_custom(
    request: Request,
    file: UploadFile = File(...),
    uploader: Optional[str] = Form(None),
    strategy_numeric: Optional[str] = Form(None),
    strategy_categorical: Optional[str] = Form(None),
    use_knn: Optional[bool] = Form(False),
    n_neighbors: Optional[int] = Form(5),
    scaling_method: Optional[str] = Form(None),
    apply_encoding: Optional[bool] = Form(True),
    ordinal_mappings: Optional[str] = Form(None),
    outlier_method: Optional[str] = Form(None),
    variance_thresh: Optional[str] = Form(None),
    apply_pca: Optional[bool] = Form(False),
    n_components: Optional[str] = Form(None),
    additional_fields_json: Optional[str] = Form("[]"),
):
    """Ingest and preprocess a structured dataset with custom per-column pipeline settings."""
    form_data = await request.form()

    def safe_float(value):
        if value and str(value).strip() not in ("", "null", "string"):
            try:
                return float(value)
            except ValueError:
                return None
        return None

    def safe_json(value, default):
        if value and str(value).strip() not in ("", "null"):
            try:
                return json.loads(value)
            except Exception:
                return default
        return default

    final_variance_thresh = safe_float(form_data.get("variance_thresh"))
    final_n_components = safe_float(form_data.get("n_components"))
    ordinal_map = safe_json(ordinal_mappings, None)
    processed_fields = safe_json(additional_fields_json, [])
    per_col_impute_map = safe_json(form_data.get("per_col_impute_map"), {})
    per_col_encoding_map = safe_json(form_data.get("per_col_encoding_map"), {})
    per_col_outlier_map = safe_json(form_data.get("per_col_outlier_map"), {})
    per_col_scaling_map = safe_json(form_data.get("per_col_scaling_map"), {})

    class UserFields:
        def __init__(self):
            self.aadhaar = "AadhaarNo"
            self.pan = "PAN"
            self.dob = "DOB"
            self.age = "Age"
            self.gender = "Gender"
            self.title = "Title"
            self.email = "Email"
            self.phone = "Phone"
            self.pincode = "Pincode"
            self.state = "State"
            self.city = "City"
            self.income = "Income"
            self.additional_fields = []

    user_fields = UserFields()
    user_fields.additional_fields = processed_fields

    result = await handle_structured_full(
        file=file,
        uploader=uploader or "anonymous",
        strategy_numeric=strategy_numeric or "median",
        strategy_categorical=strategy_categorical or "mode",
        use_knn=use_knn,
        n_neighbors=n_neighbors,
        scaling_method=scaling_method,
        apply_encoding=apply_encoding,
        ordinal_mappings=ordinal_map,
        outlier_method=outlier_method,
        variance_thresh=final_variance_thresh,
        apply_pca=apply_pca,
        n_components=final_n_components,
        user_fields=user_fields,
        per_col_impute_map=per_col_impute_map,
        per_col_encoding_map=per_col_encoding_map,
        per_col_outlier_map=per_col_outlier_map,
        per_col_scaling_map=per_col_scaling_map,
    )

    def clean_for_json(obj):
        if isinstance(obj, pd.DataFrame):
            return obj.replace([np.nan, np.inf, -np.inf], None).to_dict(orient="records")
        elif isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_for_json(v) for v in obj]
        elif isinstance(obj, (float, np.floating)):
            if np.isnan(obj) or np.isinf(obj):
                return None
        return obj

    return clean_for_json(result)


@app.post("/ingest")
async def ingest_data(
    file: UploadFile = File(...),
    dataset_type: str = Form(...),
    uploader: str = Form("anonymous"),
):
    """Ingest a dataset — supports structured (CSV/Excel/JSON), semi-structured, or unstructured ZIP."""
    if dataset_type == "structured":
        result = await handle_structured_full(file, uploader)
        return {
            "message": "Structured dataset successfully processed ✅",
            "metadata": result["metadata"],
            "prevlen": result.get("prevlen"),
            "preview": result.get("preprocessed_data_preview"),
        }
    elif dataset_type == "semi":
        return await handle_semistructured_data(file, uploader)
    elif dataset_type == "unstructured":
        return await handle_unstructured_bulk_zip(file, uploader)
    else:
        return {"error": "Invalid dataset_type. Use: structured | semi | unstructured"}


# =====================================================
# IN-MEMORY DATASET STORE (upload → query workflow)
# =====================================================
DATASETS: Dict[str, Any] = {}


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or JSON dataset and return a file_id for subsequent queries."""
    content = await file.read()
    filename = file.filename
    file_id = str(uuid.uuid4())

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
    elif filename.endswith(".json"):
        df = pd.read_json(io.BytesIO(content))
    else:
        return {"error": "Unsupported file type. Please upload CSV or JSON."}

    DATASETS[file_id] = df
    return {
        "message": "File uploaded successfully",
        "file_id": file_id,
        "filename": filename,
        "rows": len(df),
        "columns": list(df.columns),
    }


@app.get("/api/columns")
async def get_columns(file_id: str = Query(...)):
    """Return column metadata for an uploaded dataset."""
    if file_id not in DATASETS:
        return {"error": "Invalid or expired file_id. Please re-upload the dataset."}
    df = DATASETS[file_id]
    columns = [
        {
            "name": col,
            "dtype": str(df[col].dtype),
            "unique_values": df[col].dropna().unique().tolist()[:20],
        }
        for col in df.columns
    ]
    return {"columns": columns}


@app.get("/api/query")
async def query_dataset(request: Request, file_id: str = Query(...)):
    """Query an uploaded dataset with column-level filter operators (==, !=, >, <, >=, <=)."""
    if file_id not in DATASETS:
        return {"error": "Invalid or expired file_id. Please re-upload the dataset."}

    df = DATASETS[file_id].copy()
    params = dict(request.query_params)
    params.pop("file_id", None)

    operators = ["==", "!=", ">=", "<=", ">", "<", "="]

    for key, value in params.items():
        if key not in df.columns:
            continue
        try:
            op_used = next((op for op in operators if op in value), None)
            if op_used is None:
                continue
            val = value.split(op_used)[1].strip()
            try:
                val_num = float(val)
                is_numeric = True
            except Exception:
                is_numeric = False

            if op_used in ["=", "=="]:
                df = df[df[key] == val_num] if is_numeric else df[df[key].astype(str).str.lower() == val.lower()]
            elif op_used == "!=":
                df = df[df[key] != val_num] if is_numeric else df[df[key].astype(str).str.lower() != val.lower()]
            elif op_used == ">":
                df = df[df[key] > val_num]
            elif op_used == "<":
                df = df[df[key] < val_num]
            elif op_used == ">=":
                df = df[df[key] >= val_num]
            elif op_used == "<=":
                df = df[df[key] <= val_num]
        except Exception:
            continue

    numeric_summary = {}
    categorical_summary = {}
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.number):
            numeric_summary[col] = {
                "mean": float(df[col].mean()) if not df[col].empty else None,
                "median": float(df[col].median()) if not df[col].empty else None,
                "min": float(df[col].min()) if not df[col].empty else None,
                "max": float(df[col].max()) if not df[col].empty else None,
            }
        else:
            categorical_summary[col] = {
                "unique_count": int(df[col].nunique()),
                "top_values": df[col].value_counts().head(3).to_dict(),
            }

    df = df.replace([np.nan, np.inf, -np.inf], None)

    def clean_json(obj):
        if isinstance(obj, dict):
            return {k: clean_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_json(v) for v in obj]
        elif isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    return clean_json({
        "row_count": int(len(df)),
        "rows": df.to_dict(orient="records"),
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    })


# =====================================================
# FILE SYSTEM PATHS
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "preprocessed_data")


def _load_df_from_data_dir(filename: str) -> pd.DataFrame:
    """Load a preprocessed CSV or JSON file from the data directory."""
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    if filename.lower().endswith(".csv"):
        return pd.read_csv(filepath)
    if filename.lower().endswith(".json"):
        return pd.read_json(filepath)
    raise ValueError("Unsupported file type (CSV/JSON only)")


# =====================================================
# REPORT ROUTER
# =====================================================
report_router = APIRouter(prefix="/api", tags=["reports"])


@report_router.get("/reports1")
async def list_preprocessed_reports():
    """List all preprocessed report files."""
    files = []
    for filename in os.listdir(DATA_DIR):
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.isfile(filepath):
            stat = os.stat(filepath)
            created_time = datetime.datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S")
            files.append({"id": filename, "name": filename, "date": created_time})
    return files


@report_router.get("/report")
async def download_report(id: str):
    """Download a preprocessed report file by name."""
    path = os.path.join(DATA_DIR, id)
    if not os.path.exists(path):
        return JSONResponse(status_code=404, content={"error": "File not found"})
    return FileResponse(path, filename=id, media_type="application/octet-stream")


@report_router.delete("/reports")
async def delete_report(id: str):
    """Delete a preprocessed report file."""
    path = os.path.join(DATA_DIR, id)
    if os.path.exists(path):
        os.remove(path)
        return {"message": "File deleted"}
    return JSONResponse(status_code=404, content={"error": "File not found"})


# =====================================================
# ANALYSIS ROUTER
# =====================================================
analysis_router = APIRouter(prefix="/api", tags=["analysis"])


@analysis_router.get("/file-columns")
def file_columns(file: str = Query(...)):
    """Return column names and dtypes for a preprocessed file."""
    df = _load_df_from_data_dir(file)
    cols = [{"name": c, "dtype": str(df[c].dtype)} for c in df.columns]
    return {"columns": cols}


@analysis_router.get("/distributions")
def distributions(file: str = Query(...), bins: int = 20):
    """Return histograms, percentiles, outlier counts, and missing values per column."""
    df = _load_df_from_data_dir(file)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    dist_out: Dict = {"distributions": {}, "percentiles": {}}

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) == 0:
            dist_out["distributions"][col] = {"bins": [], "counts": []}
            dist_out["percentiles"][col] = {}
            continue
        counts, bin_edges = np.histogram(series, bins=bins)
        dist_out["distributions"][col] = {"bins": bin_edges.tolist(), "counts": counts.tolist()}
        dist_out["percentiles"][col] = {
            "p01": float(np.percentile(series, 1)),
            "p25": float(np.percentile(series, 25)),
            "p50": float(np.percentile(series, 50)),
            "p75": float(np.percentile(series, 75)),
            "p99": float(np.percentile(series, 99)),
        }

    outlier_counts: Dict[str, int] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) == 0:
            outlier_counts[col] = 0
            continue
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        outlier_counts[col] = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())

    return {
        "distributions": dist_out["distributions"],
        "percentiles": dist_out["percentiles"],
        "outliers": outlier_counts,
        "missing": df.isna().sum().to_dict(),
    }


@analysis_router.get("/stats")
def stats_tests(file: str = Query(...), shapiro_max: int = 5000):
    """Return statistical tests (normality, skew, kurtosis, mean, std) per numeric column."""
    df = _load_df_from_data_dir(file)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    result: Dict[str, Any] = {}

    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        sample = s.sample(min(len(s), shapiro_max), random_state=42) if len(s) > shapiro_max else s
        try:
            _, normality_p = stats.shapiro(sample)
            normality_p = float(normality_p)
        except Exception:
            normality_p = None
        result[col] = {
            "count": int(len(s)),
            "mean": float(np.mean(s)),
            "std": float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
            "skew": float(stats.skew(s)) if len(s) > 2 else 0.0,
            "kurtosis": float(stats.kurtosis(s)) if len(s) > 3 else 0.0,
            "normality_p": normality_p,
        }
    return {"stats": result}


@analysis_router.get("/profile")
def profile(file: str = Query(...)):
    """Generate an HTML profiling report using ydata-profiling."""
    try:
        from ydata_profiling import ProfileReport  # type: ignore
    except Exception:
        raise HTTPException(status_code=500, detail="ydata-profiling not installed. Run: pip install ydata-profiling")
    df = _load_df_from_data_dir(file)
    report = ProfileReport(df, title=f"Profile: {file}", minimal=True)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    report.to_file(tmp.name)
    return FileResponse(tmp.name, media_type="text/html", filename=f"profile_{os.path.basename(file)}.html")


@analysis_router.post("/automl")
def automl(payload: Dict[str, Any] = Body(...)):
    """
    Light AutoML endpoint — RandomForest classification or regression.

    Request body: { "file": "...", "target": "...", "test_size": 0.2 }
    """
    file = payload.get("file")
    target = payload.get("target")
    test_size = float(payload.get("test_size", 0.2))

    if not file or not target:
        raise HTTPException(status_code=400, detail="file and target are required")

    df = _load_df_from_data_dir(file)
    if target not in df.columns:
        raise HTTPException(status_code=400, detail=f"target '{target}' not in dataset")

    df = df.dropna(subset=[target])
    y = df[target]
    is_classification = (y.dtype == "object") or (y.nunique() <= 20)
    X = pd.get_dummies(df.drop(columns=[target]), drop_first=True)
    X = X.fillna(X.median(numeric_only=True))
    if is_classification and y.dtype != "object":
        y = y.astype("category")

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if is_classification else None
    )

    if is_classification:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, f1_score
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = {
            "task": "classification",
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        }
    else:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        model = RandomForestRegressor(n_estimators=300, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = {
            "task": "regression",
            "r2": float(r2_score(y_test, y_pred)),
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(math.sqrt(mean_squared_error(y_test, y_pred))),
        }

    importances = getattr(model, "feature_importances_", None)
    feat_importances = []
    if importances is not None:
        fi_pairs = sorted(zip(X.columns.tolist(), importances.tolist()), key=lambda x: x[1], reverse=True)[:20]
        feat_importances = [{"feature": f, "importance": float(v)} for f, v in fi_pairs]

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "metrics": metrics,
        "feature_importances": feat_importances,
    }


@analysis_router.get("/preprocessed-datasets")
def list_preprocessed_datasets():
    """Return all available preprocessed CSV or JSON files."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        return {"datasets": []}
    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv") or f.endswith(".json")]
    return {"datasets": files}


@analysis_router.get("/analysis")
def analyze_dataset(file: str = Query(...)):
    """Return numeric summary and trend data for a preprocessed file."""
    filepath = os.path.join(DATA_DIR, file)
    if not os.path.exists(filepath):
        return {"error": "File not found"}

    df = pd.read_csv(filepath) if file.endswith(".csv") else pd.read_json(filepath)

    summary = {
        col: {"mean": float(df[col].mean()), "min": float(df[col].min()), "max": float(df[col].max())}
        for col in df.select_dtypes(include=["int64", "float64"]).columns
    }

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if "date" in df.columns:
        trend_data = df.groupby("date")[numeric_cols].mean(numeric_only=True).reset_index().rename(columns={"date": "name"}).to_dict(orient="records")
    else:
        trend_data = [{"name": str(i), **{col: float(df[col].iloc[i]) for col in numeric_cols}} for i in range(min(len(df), 100))]

    return {"file": file, "summary": summary, "trend_data": trend_data, "row_count": len(df)}


# =====================================================
# REGISTER ROUTERS
# =====================================================
app.include_router(report_router)
app.include_router(analysis_router)


# =====================================================
# ENTRY POINT
# =====================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
