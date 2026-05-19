import pandas as pd
import io
import os
from typing import List

from structured.preprocessing_engine import StructuredPreprocessingEngine


async def handle_structured_full(
    file,
    uploader: str,
    strategy_numeric: str = "none",
    strategy_categorical: str = "none",
    use_knn: bool = False,
    n_neighbors: int = 5,
    scaling_method: str = "none",
    apply_encoding: bool = True,
    ordinal_mappings: dict = None,
    outlier_method: str = "none",
    variance_thresh: float = None,
    n_components: float = None,
    apply_pca: float = None,
    user_fields: List[str] = None,
    per_col_impute_map: dict = None,
    per_col_encoding_map: dict = None,
    per_col_outlier_map: dict = None,
    per_col_scaling_map: dict = None,
):
    """
    Full structured data ingestion pipeline.

    Steps:
    1. Load file (CSV / Excel / JSON)
    2. Apply StructuredPreprocessingEngine (imputation, outlier handling,
       encoding, scaling, feature selection, Indian ID validation)
    3. Save processed CSV to preprocessed_data/
    4. Return metadata + transformation log + preview

    Supported formats: .csv, .xlsx, .json
    """
    contents = await file.read()
    filename = file.filename.lower()

    # ------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif filename.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(contents))
        elif filename.endswith(".json"):
            df = pd.read_json(io.BytesIO(contents))
        else:
            return {"error": "Unsupported structured format. Use CSV, Excel, or JSON."}
    except Exception as e:
        return {"error": f"Failed to read file: {str(e)}"}

    prelen = len(df)

    # ------------------------------------------------
    # 2. Apply preprocessing engine
    # ------------------------------------------------
    df_processed, transformation_log = StructuredPreprocessingEngine.apply_all(
        df=df,
        strategy_numeric=strategy_numeric,
        strategy_categorical=strategy_categorical,
        use_knn=use_knn,
        n_neighbors=n_neighbors,
        scaling_method=scaling_method,
        apply_encoding=apply_encoding,
        ordinal_mappings=ordinal_mappings,
        outlier_method=outlier_method,
        variance_thresh=variance_thresh,
        user_fields=user_fields,
        per_col_impute_map=per_col_impute_map,
        per_col_encoding_map=per_col_encoding_map,
        per_col_outlier_map=per_col_outlier_map,
        per_col_scaling_map=per_col_scaling_map,
    )

    # ------------------------------------------------
    # 3. Convert boolean columns → int
    # ------------------------------------------------
    bool_cols = df_processed.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        df_processed[bool_cols] = df_processed[bool_cols].astype(int)

    # ------------------------------------------------
    # 4. Save processed dataset
    # ------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(BASE_DIR, "preprocessed_data")
    os.makedirs(output_dir, exist_ok=True)

    import time
    base_name = os.path.splitext(file.filename)[0]
    output_filename = f"{base_name}_processed_{int(time.time())}.csv"
    output_path = os.path.join(output_dir, output_filename)
    df_processed.to_csv(output_path, index=False)

    # ------------------------------------------------
    # 5. Return response
    # ------------------------------------------------
    return {
        "status": "success",
        "message": "Structured dataset successfully processed",
        "metadata": {
            "filename": file.filename,
            "uploader": uploader,
            "type": "structured",
            "columns": list(df_processed.columns),
            "rows": int(len(df_processed)),
            "duplicates_removed": int(prelen - len(df_processed)),
            "saved_path": output_path,
        },
        "transformation_log": transformation_log,
        "preprocessed_data_preview": df_processed.head(5).to_dict(orient="records"),
    }