import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from scipy import stats
import datetime
import re
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


# -----------------------
# 1️⃣ Cleaning & Imputation (GLOBAL)
# -----------------------

# def impute_missing_values(df, strategy_numeric='median', strategy_categorical='mode', use_knn=False, n_neighbors=5):
#     df = df.copy()
#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

#     # Categorical imputation
#     for col in categorical_cols:
#         if strategy_categorical == 'mode':
#             df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
#         elif strategy_categorical == 'unknown':
#             df[col] = df[col].fillna('Unknown')

#     # Numeric imputation
#     if use_knn and numeric_cols:
#         scaler = MinMaxScaler()
#         df_scaled = scaler.fit_transform(df[numeric_cols])
#         imputer = KNNImputer(n_neighbors=n_neighbors)
#         df[numeric_cols] = scaler.inverse_transform(imputer.fit_transform(df_scaled))
#     else:
#         for col in numeric_cols:
#             if strategy_numeric == 'median':
#                 df[col] = df[col].fillna(df[col].median())
#             elif strategy_numeric == 'mean':
#                 df[col] = df[col].fillna(df[col].mean())
#             elif strategy_numeric == 'zero':
#                 df[col] = df[col].fillna(0)
#     return df

# def impute_missing_values(
#     df,
#     strategy_numeric='median',
#     strategy_categorical='mode',
#     use_knn=False,
#     n_neighbors=5,
#     add_missing_indicator=False,
#     drop_high_missing=False,
#     missing_threshold=0.5,
#     columns_to_drop=None,
#     adaptive_numeric=False,
#     report_missing=False
# ):
#     """
#     Advanced global imputation engine.

#     Parameters:
#     - drop_high_missing: enable drop logic
#     - missing_threshold: threshold (0.5 = 50%)
#     - columns_to_drop: user-approved columns to drop
#     - adaptive_numeric: auto mean/median based on skew
#     - report_missing: return missing report for frontend
#     """

#     df = df.copy()
#     columns_to_drop = columns_to_drop or []

#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

#     missing_report = {}

#     # ====================================================
#     # 1️⃣ Detect High Missing Columns
#     # ====================================================
#     for col in df.columns:
#         missing_ratio = df[col].isna().mean()
#         missing_report[col] = float(missing_ratio)

#         if drop_high_missing and missing_ratio >= missing_threshold:
#             if col in columns_to_drop:
#                 df.drop(columns=[col], inplace=True)

#     # Refresh columns after potential drop
#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

#     # ====================================================
#     # 2️⃣ CATEGORICAL IMPUTATION
#     # ====================================================
#     for col in categorical_cols:

#         if add_missing_indicator:
#             df[f"{col}_was_missing"] = df[col].isna().astype(int)

#         if strategy_categorical not in ['mode', 'unknown']:
#             strategy_categorical = 'mode'

#         if strategy_categorical == 'mode':
#             mode_val = df[col].mode()
#             fill_val = mode_val[0] if not mode_val.empty else "Unknown"
#             df[col] = df[col].fillna(fill_val)

#         elif strategy_categorical == 'unknown':
#             df[col] = df[col].fillna("Unknown")

#     # ====================================================
#     # 3️⃣ NUMERIC IMPUTATION
#     # ====================================================
#     if use_knn and numeric_cols:

#         scaler = MinMaxScaler()
#         scaled = scaler.fit_transform(df[numeric_cols])

#         imputer = KNNImputer(n_neighbors=n_neighbors)
#         imputed = imputer.fit_transform(scaled)

#         df[numeric_cols] = scaler.inverse_transform(imputed)

#     else:
#         for col in numeric_cols:

#             if add_missing_indicator:
#                 df[f"{col}_was_missing"] = df[col].isna().astype(int)

#             if df[col].notna().sum() == 0:
#                 df[col] = df[col].fillna(0)
#                 continue

#             # Adaptive logic
#             if adaptive_numeric:
#                 skewness = df[col].skew()
#                 if abs(skewness) > 1:
#                     df[col] = df[col].fillna(df[col].median())
#                 else:
#                     df[col] = df[col].fillna(df[col].mean())
#                 continue

#             # Standard strategies
#             if strategy_numeric not in ['median', 'mean', 'zero']:
#                 strategy_numeric = 'median'

#             if strategy_numeric == 'median':
#                 df[col] = df[col].fillna(df[col].median())

#             elif strategy_numeric == 'mean':
#                 df[col] = df[col].fillna(df[col].mean())

#             elif strategy_numeric == 'zero':
#                 df[col] = df[col].fillna(0)

#     # ====================================================
#     # 4️⃣ Return With Optional Missing Report
#     # ====================================================
#     if report_missing:
#         return df, missing_report

#     return df

def impute_missing_values(
    df,
    strategy_numeric='median',
    strategy_categorical='mode',
    use_knn=False,
    n_neighbors=5,
    add_missing_indicator=False,
    drop_high_missing=False,
    missing_threshold=0.5,
    columns_to_drop=None,
    adaptive_numeric=False,
    report_missing=False
):
    """
    Advanced global imputation engine (Production Safe).

    Behavior:
    - Detects high-missing columns
    - Drops only if explicitly approved (Option A)
    - Supports adaptive numeric logic
    - Supports KNN imputation
    - Supports missing indicator columns
    - Returns structured missing report if requested
    """

    df = df.copy()
    columns_to_drop = columns_to_drop or []

    # -------------------------
    # Strategy Validation (ONCE)
    # -------------------------
    if strategy_numeric not in ['median', 'mean', 'zero']:
        strategy_numeric = 'median'

    if strategy_categorical not in ['mode', 'unknown']:
        strategy_categorical = 'mode'

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    missing_report = {}
    high_missing_columns = []

    # ====================================================
    # 1️⃣ Detect High Missing Columns (Option A Logic)
    # ====================================================
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_ratio = float(df[col].isna().mean())

        missing_report[col] = {
            "missing_count": missing_count,
            "missing_ratio": missing_ratio,
            "above_threshold": missing_ratio >= missing_threshold
        }

        if drop_high_missing and missing_ratio >= missing_threshold:
            high_missing_columns.append(col)

    # Drop ONLY user-approved columns
    approved_to_drop = [col for col in high_missing_columns if col in columns_to_drop]

    if approved_to_drop:
        df.drop(columns=approved_to_drop, inplace=True)

    # Refresh column types after drop
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # ====================================================
    # 2️⃣ Add Missing Indicators (Before Imputation)
    # ====================================================
    if add_missing_indicator:
        for col in numeric_cols + categorical_cols:
            if df[col].isna().sum() > 0:
                df[f"{col}_was_missing"] = df[col].isna().astype(int)

    # ====================================================
    # 3️⃣ CATEGORICAL IMPUTATION
    # ====================================================
    for col in categorical_cols:

        if strategy_categorical == 'mode':
            mode_val = df[col].mode()
            fill_val = mode_val[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

        elif strategy_categorical == 'unknown':
            df[col] = df[col].fillna("Unknown")

    # ====================================================
    # 4️⃣ NUMERIC IMPUTATION
    # ====================================================
    if use_knn and numeric_cols:

        # Exclude ID-like and indicator columns from KNN
        knn_cols = [
            c for c in numeric_cols
            if not c.endswith("_was_missing")
            and c.lower() not in ("id", "index", "serial", "no")
        ]

        if knn_cols:
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(df[knn_cols])

            imputer = KNNImputer(n_neighbors=n_neighbors)
            imputed = imputer.fit_transform(scaled)

            df[knn_cols] = scaler.inverse_transform(imputed)

    else:
        for col in numeric_cols:

            if df[col].notna().sum() == 0:
                df[col] = df[col].fillna(0)
                continue

            if adaptive_numeric:
                skewness = df[col].skew()
                if abs(skewness) > 1:
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mean())
                continue

            if strategy_numeric == 'median':
                df[col] = df[col].fillna(df[col].median())

            elif strategy_numeric == 'mean':
                df[col] = df[col].fillna(df[col].mean())

            elif strategy_numeric == 'zero':
                df[col] = df[col].fillna(0)

    # ====================================================
    # 5️⃣ Return Structured Output
    # ====================================================
    if report_missing:
        return df, {
            "missing_summary": missing_report,
            "high_missing_detected": high_missing_columns,
            "columns_dropped": approved_to_drop
        }

    return df


# def detect_and_handle_outliers(df, method=None, z_thresh=3):
#     if method is None:
#         return df
#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     for col in numeric_cols:
#         if method == 'zscore':
#             z_scores = np.abs(stats.zscore(df[col], nan_policy='omit'))
#             df.loc[z_scores > z_thresh, col] = np.sign(df.loc[z_scores > z_thresh, col]) * np.percentile(df[col], 95)
#         elif method == 'iqr':
#             Q1 = df[col].quantile(0.25)
#             Q3 = df[col].quantile(0.75)
#             IQR = Q3 - Q1
#             lower = Q1 - 1.5 * IQR
#             upper = Q3 + 1.5 * IQR
#             df[col] = np.clip(df[col], lower, upper)
#     return df


def detect_and_handle_outliers(
    df,
    method=None,
    z_thresh=3,
    action="cap",          # cap | remove | flag | none
    contamination=0.05,
    report=False
):
    """
    Advanced global outlier handling engine.

    Parameters:
    - method: 'zscore', 'iqr', 'isolation_forest'
    - action: 'cap', 'remove', 'flag', 'none'
    - contamination: used for IsolationForest
    - report: return structured report
    """

    if method is None:
        return df

    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    outlier_report = {
        "method": method,
        "action": action,
        "column_summary": {},
        "rows_removed": 0
    }

    # ====================================================
    # Z-SCORE METHOD
    # ====================================================
    if method == "zscore":

        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue

            z_scores = np.abs(stats.zscore(series))
            outlier_index = series.index[z_scores > z_thresh]

            outlier_report["column_summary"][col] = len(outlier_index)

            if action == "cap":
                cap_value = np.percentile(series, 95)
                df.loc[outlier_index, col] = np.sign(df.loc[outlier_index, col]) * cap_value

            elif action == "remove":
                df.drop(index=outlier_index, inplace=True)

            elif action == "flag":
                df[f"{col}_outlier"] = 0
                df.loc[outlier_index, f"{col}_outlier"] = 1

    # ====================================================
    # IQR METHOD
    # ====================================================
    elif method == "iqr":

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outlier_mask = (df[col] < lower) | (df[col] > upper)
            outlier_count = int(outlier_mask.sum())

            outlier_report["column_summary"][col] = outlier_count

            if action == "cap":
                df[col] = np.clip(df[col], lower, upper)

            elif action == "remove":
                df = df[~outlier_mask]

            elif action == "flag":
                df[f"{col}_outlier"] = outlier_mask.astype(int)

    # ====================================================
    # ISOLATION FOREST (Multivariate)
    # ====================================================
    elif method == "isolation_forest":

        if numeric_cols:

            model = IsolationForest(
                contamination=contamination,
                random_state=42
            )

            preds = model.fit_predict(df[numeric_cols])
            outlier_mask = preds == -1

            outlier_count = int(outlier_mask.sum())

            outlier_report["column_summary"]["multivariate"] = outlier_count

            if action == "remove":
                df = df[~outlier_mask]

            elif action == "flag":
                df["multivariate_outlier"] = outlier_mask.astype(int)

            # capping not applicable for multivariate
            elif action == "cap":
                pass

    # ====================================================
    # Final Reporting
    # ====================================================
    if report:
        outlier_report["rows_removed"] = (
            0 if action != "remove" else None
        )
        return df, outlier_report

    return df


# def convert_data_types(df):
#     for col in df.columns:
#         if df[col].dtype == 'object':
#             try:
#                 df[col] = pd.to_datetime(df[col])
#             except:
#                 pass
#         elif df[col].dtype == 'float64':
#             df[col] = df[col].astype(float)
#         elif df[col].dtype == 'int64':
#             df[col] = df[col].astype(int)
#     return df

def convert_data_types(
    df,
    convert_numeric_strings=True,
    convert_datetime=True,
    convert_booleans=False,
    datetime_threshold=0.8
):
    """
    Intelligent data type conversion engine.

    Parameters:
    - convert_numeric_strings: convert numeric-like strings to numeric
    - convert_datetime: safely detect and convert date columns
    - convert_booleans: convert Yes/No, True/False to boolean
    - datetime_threshold: % of parsable values required for datetime conversion
    """

    df = df.copy()

    for col in df.columns:

        # Skip already numeric or datetime
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue

        # ==============================
        # 1️⃣ Numeric String Detection
        # ==============================
        if convert_numeric_strings:
            try:
                # Remove commas and currency symbols
                # cleaned = df[col].astype(str).str.replace(r"[₹,$]", "", regex=True)
                cleaned = (
                    df[col]
                    .astype(str)
                    .str.replace(r"[₹,$,]", "", regex=True)   # remove commas
                    .str.replace(r"[mM]$", "", regex=True)   # remove trailing m
                )
                numeric_converted = pd.to_numeric(cleaned, errors='coerce')

                # If most values convert successfully → accept conversion
                success_ratio = numeric_converted.notna().mean()

                if success_ratio >= 0.8:
                    df[col] = numeric_converted
                    continue
            except Exception:
                pass

        # ==============================
        # 2️⃣ Datetime Detection
        # ==============================
        if convert_datetime:
            try:
                datetime_converted = pd.to_datetime(df[col], errors='coerce')
                success_ratio = datetime_converted.notna().mean()

                if success_ratio >= datetime_threshold:
                    df[col] = datetime_converted
                    continue
            except Exception:
                pass

        # ==============================
        # 3️⃣ Boolean Detection
        # ==============================
        if convert_booleans:
            lower_vals = df[col].astype(str).str.lower().unique()

            if set(lower_vals).issubset({'true', 'false'}):
                df[col] = df[col].astype(str).str.lower().map({'true': True, 'false': False})
                continue

            if set(lower_vals).issubset({'yes', 'no'}):
                df[col] = df[col].astype(str).str.lower().map({'yes': True, 'no': False})
                continue

    return df


# -----------------------
# 2️⃣ Validation & Correction
# -----------------------

# def remove_duplicates(df, apply=True):
#     if apply:
#         return df.drop_duplicates()
#     return df

def remove_duplicates(
    df,
    apply=True,
    subset=None,
    keep="first",   # 'first', 'last', False
    report=False
):
    """
    Advanced duplicate removal engine.

    Parameters:
    - subset: list of columns to check duplicates on
    - keep: 'first', 'last', or False
    - report: return structured duplicate report
    """

    if not apply:
        return df

    df = df.copy()

    initial_rows = len(df)

    df_dedup = df.drop_duplicates(subset=subset, keep=keep)

    final_rows = len(df_dedup)
    duplicates_removed = initial_rows - final_rows

    duplicate_report = {
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "duplicates_removed": duplicates_removed,
        "subset_used": subset,
        "keep_strategy": keep
    }

    if report:
        return df_dedup, duplicate_report

    return df_dedup


# def standardize_categorical(df, apply=True):
#     if not apply:
#         return df
#     cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
#     for col in cat_cols:
#         df[col] = df[col].astype(str).str.strip().str.title()
#     return df


def standardize_categorical(
    df,
    apply=True,
    case="lower",            # 'lower', 'upper', 'title', 'none'
    remove_special=False,
    normalize_spaces=True,
    report=False
):
    """
    Advanced categorical standardization engine.

    Parameters:
    - case: control text casing
    - remove_special: remove non-alphanumeric characters
    - normalize_spaces: collapse multiple spaces
    - report: return structured report
    """

    if not apply:
        return df

    df = df.copy()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    standardization_report = {
        "columns_processed": [],
        "case_applied": case,
        "remove_special": remove_special
    }

    for col in cat_cols:

        original_series = df[col]

        # Preserve NaN
        mask_notna = original_series.notna()
        series = original_series[mask_notna].astype(str)

        # Trim
        series = series.str.strip()

        # Normalize spaces
        if normalize_spaces:
            series = series.str.replace(r"\s+", " ", regex=True)

        # Remove special characters (optional)
        if remove_special:
            series = series.str.replace(r"[^A-Za-z0-9 ]", "", regex=True)

        # Apply casing
        if case == "lower":
            series = series.str.lower()
        elif case == "upper":
            series = series.str.upper()
        elif case == "title":
            series = series.str.title()
        elif case == "none":
            pass

        df.loc[mask_notna, col] = series

        standardization_report["columns_processed"].append(col)

    if report:
        return df, standardization_report

    return df


# def correct_synonyms(df, mapping_dict=None):
#     if not mapping_dict:
#         return df
#     for col, mapping in mapping_dict.items():
#         if col in df.columns:
#             df[col] = df[col].replace(mapping)
#     return df

def correct_synonyms(
    df,
    mapping_dict=None,
    case_insensitive=True,
    normalize_before=True,
    report=False
):
    """
    Advanced synonym correction engine.

    Parameters:
    - mapping_dict: {column: {old_value: new_value}}
    - case_insensitive: match values ignoring case
    - normalize_before: strip whitespace before mapping
    - report: return structured report
    """

    if not mapping_dict:
        return df

    df = df.copy()

    synonym_report = {
        "columns_processed": {},
        "case_insensitive": case_insensitive
    }

    for col, mapping in mapping_dict.items():

        if col not in df.columns:
            continue

        # Only apply to categorical columns
        if not pd.api.types.is_object_dtype(df[col]) and not pd.api.types.is_categorical_dtype(df[col]):
            continue

        series = df[col]

        if normalize_before:
            series = series.astype(str).str.strip()

        if case_insensitive:
            # Build lowercase mapping
            mapping_lower = {str(k).lower(): v for k, v in mapping.items()}

            mask_notna = series.notna()
            lower_series = series[mask_notna].str.lower()

            replacements = lower_series.map(mapping_lower)

            changed_mask = replacements.notna()
            # df.loc[mask_notna[mask_notna].index[changed_mask], col] = replacements[changed_mask].values
            df.loc[replacements.index[changed_mask], col] = replacements[changed_mask]

            changes_count = int(changed_mask.sum())

        else:
            before = series.copy()
            df[col] = series.replace(mapping)
            changes_count = int((before != df[col]).sum())

        synonym_report["columns_processed"][col] = {
            "total_replacements": changes_count,
            "mapping_used": mapping
        }

    if report:
        return df, synonym_report

    return df


# -----------------------
# 3️⃣ Feature Engineering & Transformation
# -----------------------

# def encode_categorical(df, apply_encoding=False, ordinal_mappings=None):
#     if not apply_encoding:
#         return df
#     df_encoded = df.copy()
#     cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
#     for col in cat_cols:
#         if ordinal_mappings and col in ordinal_mappings:
#             order = ordinal_mappings[col]
#             mapping = {k: i for i, k in enumerate(order)}
#             df_encoded[col] = df_encoded[col].map(mapping).fillna(0)
#         else:
#             unique_vals = df[col].nunique()
#             if unique_vals <= 10:
#                 dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
#                 df_encoded = pd.concat([df_encoded, dummies], axis=1)
#                 df_encoded.drop(columns=[col], inplace=True)
#             else:
#                 freq_map = df[col].value_counts(normalize=True).to_dict()
#                 df_encoded[col] = df[col].map(freq_map)
#     bool_cols = df_encoded.select_dtypes(include=['bool']).columns
#     df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)
#     return df_encoded


def encode_categorical(
    df,
    apply_encoding=False,
    ordinal_mappings=None,
    method="auto",            # auto | one_hot | frequency | ordinal | none
    one_hot_threshold=10,
    drop_first=True,
    rare_threshold=None,
    report=False
):
    """
    Advanced categorical encoding engine.

    Parameters:
    - method: global encoding strategy
    - one_hot_threshold: max unique values for one-hot in auto mode
    - drop_first: whether to drop first dummy column
    - rare_threshold: group categories below frequency threshold
    - report: return structured encoding report
    """

    if not apply_encoding:
        return df

    df_encoded = df.copy()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    ordinal_mappings = ordinal_mappings or {}

    encoding_report = {
        "columns_encoded": {},
        "method_used": method
    }

    for col in cat_cols:

        original_unique = df[col].nunique()
        if original_unique > 100:
            continue  # Skip encoding for very high cardinality columns

        try:
            if df[col].astype(str).str.len().max() > 50:
                continue  # Skip encoding for columns with very long string values
        except Exception:
            continue
        # ----------------------------
        # Rare Category Grouping
        # ----------------------------
        if rare_threshold is not None:
            freq = df[col].value_counts(normalize=True)
            rare_categories = freq[freq < rare_threshold].index
            df_encoded[col] = df_encoded[col].replace(rare_categories, "Other")

        # ----------------------------
        # Ordinal Encoding
        # ----------------------------
        if method == "ordinal" or col in ordinal_mappings:
            order = ordinal_mappings.get(col)

            if order:
                mapping = {k: i for i, k in enumerate(order)}
            else:
                order = df_encoded[col].value_counts().index.tolist()
                mapping = {k: i for i, k in enumerate(order)}

            df_encoded[col] = df_encoded[col].map(mapping).fillna(0)

            encoding_report["columns_encoded"][col] = {
                "type": "ordinal",
                "unique_before": original_unique
            }

        # ----------------------------
        # One-Hot Encoding
        # ----------------------------
        elif method == "one_hot" or (
            method == "auto" and original_unique <= one_hot_threshold
        ):

            dummies = pd.get_dummies(
                df_encoded[col],
                prefix=col,
                drop_first=drop_first
            )

            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded.drop(columns=[col], inplace=True)

            encoding_report["columns_encoded"][col] = {
                "type": "one_hot",
                "unique_before": original_unique,
                "new_columns_created": list(dummies.columns)
            }

        # ----------------------------
        # Frequency Encoding
        # ----------------------------
        elif method == "frequency" or method == "auto":

            freq_map = df_encoded[col].value_counts(normalize=True).to_dict()
            df_encoded[col] = df_encoded[col].map(freq_map)

            encoding_report["columns_encoded"][col] = {
                "type": "frequency",
                "unique_before": original_unique
            }

        # ----------------------------
        # None (skip)
        # ----------------------------
        elif method == "none":
            continue

    # Convert boolean columns to int
    bool_cols = df_encoded.select_dtypes(include=['bool']).columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    if report:
        return df_encoded, encoding_report

    return df_encoded


# def scale_numerical(df, method=None):
#     if method is None:
#         return df
#     num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     if not num_cols:
#         return df
#     df_scaled = df.copy()
#     if method == 'standard':
#         scaler = StandardScaler()
#     elif method == 'minmax':
#         scaler = MinMaxScaler()
#     else:
#         return df_scaled
#     df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])
#     return df_scaled


def scale_numerical(
    df,
    method=None,
    exclude_cols=None,
    report=False
):
    """
    Advanced numerical scaling engine.

    Parameters:
    - method: 'standard', 'minmax', 'robust', or None
    - exclude_cols: list of columns to exclude from scaling
    - report: return structured scaling report
    """

    if method is None:
        return df

    df_scaled = df.copy()
    exclude_cols = exclude_cols or []

    # Select numeric columns
    numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude ID-like, binary, indicator columns
    filtered_cols = []
    for col in numeric_cols:

        if col in exclude_cols:
            continue

        # Skip ID-like columns
        if col.lower() in ("id", "index", "serial", "no"):
            continue

        # Skip dummy / binary columns
        unique_vals = df_scaled[col].dropna().unique()
        if len(unique_vals) <= 2:
            continue

        # Skip indicator columns
        if col.endswith("_was_missing") or col.endswith("_outlier"):
            continue

        filtered_cols.append(col)

    if not filtered_cols:
        return df_scaled

    # Choose scaler
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    elif method == "robust":
        scaler = RobustScaler()
    else:
        return df_scaled

    # Handle zero-variance columns
    safe_cols = [
        col for col in filtered_cols
        if df_scaled[col].std() != 0
    ]

    if safe_cols:
        df_scaled[safe_cols] = scaler.fit_transform(df_scaled[safe_cols])

    scaling_report = {
        "method_used": method,
        "columns_scaled": safe_cols,
        "columns_skipped": list(set(numeric_cols) - set(safe_cols))
    }

    if report:
        return df_scaled, scaling_report

    return df_scaled


# def select_features(df, variance_thresh=None):
#     if variance_thresh is None:
#         return df
#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     low_var_cols = [c for c in numeric_cols if df[c].var() < variance_thresh]
#     return df.drop(columns=low_var_cols)

def select_features(
    df,
    variance_thresh=None,
    exclude_cols=None,
    ignore_binary=True,
    report=False
):
    """
    Advanced feature selection engine (Variance-based).

    Parameters:
    - variance_thresh: minimum variance required to keep column
    - exclude_cols: list of columns never to remove
    - ignore_binary: skip binary columns from variance check
    - report: return structured report
    """

    if variance_thresh is None:
        return df

    df_selected = df.copy()
    exclude_cols = exclude_cols or []

    numeric_cols = df_selected.select_dtypes(include=[np.number]).columns.tolist()

    removed_cols = []

    for col in numeric_cols:

        if col in exclude_cols:
            continue

        # Skip indicator or flag columns
        if col.endswith("_was_missing") or col.endswith("_outlier"):
            continue

        # Skip binary columns
        if ignore_binary:
            unique_vals = df_selected[col].dropna().unique()
            if len(unique_vals) <= 2:
                continue

        variance = df_selected[col].var()

        if variance < variance_thresh:
            removed_cols.append(col)

    df_selected.drop(columns=removed_cols, inplace=True)

    feature_report = {
        "variance_threshold": variance_thresh,
        "columns_removed": removed_cols,
        "total_removed": len(removed_cols)
    }

    if report:
        return df_selected, feature_report

    return df_selected


# -----------------------
# 4️⃣ Field Validation & Anomaly Detection
# -----------------------


# def validate_special_fields(df: pd.DataFrame, user_fields) -> pd.DataFrame:
#     """
#     Validates domain-specific structured fields such as Aadhaar, PAN, Email, Phone, etc.
#     Adds new columns like 'is_valid_<field>' indicating validation success (True/False).
#     """
#     df_copy = df.copy()

#     # -------------------- Aadhaar --------------------
#     if hasattr(user_fields, 'aadhaar') and user_fields.aadhaar in df_copy.columns:
#         def valid_aadhaar(x):
#             return bool(re.fullmatch(r'\d{12}', str(x).strip()))
#         df_copy['is_valid_aadhaar'] = df_copy[user_fields.aadhaar].apply(valid_aadhaar)

#     # -------------------- PAN --------------------
#     if hasattr(user_fields, 'pan') and user_fields.pan in df_copy.columns:
#         def valid_pan(x):
#             return bool(re.fullmatch(r'[A-Z]{5}[0-9]{4}[A-Z]', str(x).strip().upper()))
#         df_copy['is_valid_pan'] = df_copy[user_fields.pan].apply(valid_pan)

#     # -------------------- DOB --------------------
#     if hasattr(user_fields, 'dob') and user_fields.dob in df_copy.columns:
#         df_copy[user_fields.dob] = pd.to_datetime(df_copy[user_fields.dob], errors='coerce')
#         df_copy['is_valid_dob'] = df_copy[user_fields.dob].notnull()

#     # -------------------- Age --------------------
#     if hasattr(user_fields, 'age') and user_fields.age in df_copy.columns:
#         df_copy['is_valid_age'] = df_copy[user_fields.age].apply(
#             lambda x: pd.notnull(x) and 0 <= float(x) <= 120
#         )

#     # -------------------- Cross-Check: Age vs DOB --------------------
#     if (
#         hasattr(user_fields, 'dob') and user_fields.dob in df_copy.columns and
#         hasattr(user_fields, 'age') and user_fields.age in df_copy.columns
#     ):
#         current_year = datetime.now().year
#         def age_dob_consistent(row):
#             try:
#                 if pd.notnull(row[user_fields.dob]) and pd.notnull(row[user_fields.age]):
#                     return abs((current_year - row[user_fields.dob].year) - int(row[user_fields.age])) <= 1
#                 return True
#             except Exception:
#                 return False
#         df_copy['is_age_dob_consistent'] = df_copy.apply(age_dob_consistent, axis=1)

#     # -------------------- Gender --------------------
#     if hasattr(user_fields, 'gender') and user_fields.gender in df_copy.columns:
#         valid_genders = ['Male', 'Female', 'Other']
#         df_copy['is_valid_gender'] = df_copy[user_fields.gender].astype(str).str.title().isin(valid_genders)

#     # -------------------- Gender vs Title --------------------
#     if (
#         hasattr(user_fields, 'gender') and user_fields.gender in df_copy.columns and
#         hasattr(user_fields, 'title') and user_fields.title in df_copy.columns
#     ):
#         def gender_title_match(row):
#             title = str(row[user_fields.title]).lower()
#             gender = str(row[user_fields.gender]).lower()
#             if 'mr' in title and gender != 'male':
#                 return False
#             if ('mrs' in title or 'ms' in title or 'miss' in title) and gender != 'female':
#                 return False
#             return True
#         df_copy['is_gender_title_consistent'] = df_copy.apply(gender_title_match, axis=1)

#     # -------------------- Email --------------------
#     if hasattr(user_fields, 'email') and user_fields.email in df_copy.columns:
#         email_regex = r'^[\w\.-]+@[\w\.-]+\.\w+$'
#         df_copy['is_valid_email'] = df_copy[user_fields.email].astype(str).apply(
#             lambda x: bool(re.fullmatch(email_regex, x.strip()))
#         )

#     # -------------------- Phone --------------------
#     if hasattr(user_fields, 'phone') and user_fields.phone in df_copy.columns:
#         df_copy['is_valid_phone'] = df_copy[user_fields.phone].astype(str).apply(
#             lambda x: bool(re.fullmatch(r'[6-9]\d{9}$', x.strip()))
#         )

#     # -------------------- Pincode / Zipcode --------------------
#     if hasattr(user_fields, 'pincode') and user_fields.pincode in df_copy.columns:
#         df_copy['is_valid_pincode'] = df_copy[user_fields.pincode].astype(str).apply(
#             lambda x: bool(re.fullmatch(r'\d{6}$', x.strip()))
#         )

#     # -------------------- State --------------------
#     if hasattr(user_fields, 'state') and user_fields.state in df_copy.columns:
#         df_copy['is_valid_state'] = df_copy[user_fields.state].astype(str).apply(
#             lambda x: bool(re.fullmatch(r'^[A-Za-z\s]{2,50}$', x.strip()))
#         )

#     # -------------------- City --------------------
#     if hasattr(user_fields, 'city') and user_fields.city in df_copy.columns:
#         df_copy['is_valid_city'] = df_copy[user_fields.city].astype(str).apply(
#             lambda x: bool(re.fullmatch(r'^[A-Za-z\s]{2,50}$', x.strip()))
#         )

#     # -------------------- Income --------------------
#     if hasattr(user_fields, 'income') and user_fields.income in df_copy.columns:
#         df_copy['is_valid_income'] = df_copy[user_fields.income].apply(
#             lambda x: pd.notnull(x) and isinstance(x, (int, float)) and x >= 0
#         )

#     return df_copy


def validate_special_fields(
    df: pd.DataFrame,
    user_fields,
    report=False
):
    """
    Validates domain-specific structured fields.
    Adds dynamic validation columns.
    Optionally returns structured validation report.
    """

    df_copy = df.copy()
    validation_report = {}

    def record_report(field_name, column_name):
        invalid_count = int((df_copy[column_name] == False).sum())
        validation_report[field_name] = {
            "invalid_count": invalid_count,
            "total_checked": int(df_copy[column_name].notna().sum())
        }

    # ---------------- Aadhaar ----------------
    if hasattr(user_fields, 'aadhaar') and user_fields.aadhaar in df_copy.columns:
        col = user_fields.aadhaar
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(r'\d{12}', x.strip()))
        )
        record_report("aadhaar", new_col)

    # ---------------- PAN ----------------
    if hasattr(user_fields, 'pan') and user_fields.pan in df_copy.columns:
        col = user_fields.pan
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(r'[A-Z]{5}[0-9]{4}[A-Z]', x.strip().upper()))
        )
        record_report("pan", new_col)

    # ---------------- Email ----------------
    if hasattr(user_fields, 'email') and user_fields.email in df_copy.columns:
        col = user_fields.email
        new_col = f"is_valid_{col}"
        email_regex = r'^[\w\.-]+@[\w\.-]+\.\w+$'
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(email_regex, x.strip()))
        )
        record_report("email", new_col)

    # ---------------- Phone ----------------
    if hasattr(user_fields, 'phone') and user_fields.phone in df_copy.columns:
        col = user_fields.phone
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(r'[6-9]\d{9}$', x.strip()))
        )
        record_report("phone", new_col)

    # ---------------- Pincode ----------------
    if hasattr(user_fields, 'pincode') and user_fields.pincode in df_copy.columns:
        col = user_fields.pincode
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(r'\d{6}$', x.strip()))
        )
        record_report("pincode", new_col)

    # ---------------- State ----------------
    if hasattr(user_fields, 'state') and user_fields.state in df_copy.columns:
        col = user_fields.state
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(r'^[A-Za-z\s]{2,50}$', x.strip()))
        )
        record_report("state", new_col)

    # ---------------- City ----------------
    if hasattr(user_fields, 'city') and user_fields.city in df_copy.columns:
        col = user_fields.city
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].astype(str).apply(
            lambda x: bool(re.fullmatch(r'^[A-Za-z\s]{2,50}$', x.strip()))
        )
        record_report("city", new_col)

    # ---------------- Income ----------------
    if hasattr(user_fields, 'income') and user_fields.income in df_copy.columns:
        col = user_fields.income
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].apply(
            lambda x: pd.notnull(x) and isinstance(x, (int, float)) and x >= 0
        )
        record_report("income", new_col)

    # ---------------- Age ----------------
    if hasattr(user_fields, 'age') and user_fields.age in df_copy.columns:
        col = user_fields.age
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].apply(
            # lambda x: pd.notnull(x) and 0 <= float(x) <= 120
            lambda x: pd.notnull(x) and isinstance(x, (int, float)) and 0 <= float(x) <= 120
        )
        record_report("age", new_col)

    # ---------------- DOB ----------------
    if hasattr(user_fields, 'dob') and user_fields.dob in df_copy.columns:
        col = user_fields.dob
        df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce')
        new_col = f"is_valid_{col}"
        df_copy[new_col] = df_copy[col].notnull()
        record_report("dob", new_col)

    # ---------------- Gender ----------------
    if hasattr(user_fields, 'gender') and user_fields.gender in df_copy.columns:
        col = user_fields.gender
        new_col = f"is_valid_{col}"
        valid_genders = ['male', 'female', 'other']
        df_copy[new_col] = df_copy[col].astype(str).str.lower().isin(valid_genders)
        record_report("gender", new_col)

    # ---------------- Gender vs Title ----------------
    if (
        hasattr(user_fields, 'gender') and user_fields.gender in df_copy.columns and
        hasattr(user_fields, 'title') and user_fields.title in df_copy.columns
    ):
        new_col = "is_gender_title_consistent"

        def gender_title_match(row):
            title = str(row[user_fields.title]).lower()
            gender = str(row[user_fields.gender]).lower()
            if 'mr' in title and gender != 'male':
                return False
            if any(x in title for x in ['mrs', 'ms', 'miss']) and gender != 'female':
                return False
            return True

        df_copy[new_col] = df_copy.apply(gender_title_match, axis=1)
        record_report("gender_title_consistency", new_col)

    # ---------------- Age vs DOB ----------------
    if (
        hasattr(user_fields, 'dob') and user_fields.dob in df_copy.columns and
        hasattr(user_fields, 'age') and user_fields.age in df_copy.columns
    ):
        current_year = datetime.now().year
        new_col = "is_age_dob_consistent"

        def age_dob_consistent(row):
            try:
                if pd.notnull(row[user_fields.dob]) and pd.notnull(row[user_fields.age]):
                    return abs(
                        (current_year - row[user_fields.dob].year)
                        - int(row[user_fields.age])
                    ) <= 1
                return True
            except:
                return False

        df_copy[new_col] = df_copy.apply(age_dob_consistent, axis=1)
        record_report("age_dob_consistency", new_col)

    if report:
        return df_copy, validation_report

    return df_copy


# -----------------------
# 5️⃣ Flexible Versions (Per-column Control)
# -----------------------

# def impute_missing_values_flexible(df, global_numeric='none', global_categorical='none',
#                                    per_col_map=None, use_knn=False, n_neighbors=5):
#     df = df.copy()
#     per_col_map = per_col_map or {}
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     cat_cols = df.select_dtypes(include=['object', 'category']).columns

#     for col in cat_cols:
#         method = per_col_map.get(col)
#         if method == 'mode':
#             df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
#         elif method == 'unknown':
#             df[col] = df[col].fillna('Unknown')

#     for col in num_cols:
#         method = per_col_map.get(col)
#         if method == 'mean':
#             df[col] = df[col].fillna(df[col].mean())
#         elif method == 'median':
#             df[col] = df[col].fillna(df[col].median())
#         elif method == 'zero':
#             df[col] = df[col].fillna(0)

#     if use_knn and len(num_cols) > 0:
#         scaler = MinMaxScaler()
#         scaled = scaler.fit_transform(df[num_cols])
#         imputer = KNNImputer(n_neighbors=n_neighbors)
#         df[num_cols] = scaler.inverse_transform(imputer.fit_transform(scaled))

#     return df

# NEWLY ADDED

# def impute_missing_values_flexible(df, global_numeric='none', global_categorical='none',
#                                    per_col_map=None, use_knn=False, n_neighbors=5):

#     df = df.copy()
#     per_col_map = per_col_map or {}

#     num_cols = df.select_dtypes(include=[np.number]).columns
#     cat_cols = df.select_dtypes(include=['object', 'category']).columns

#     # ==========================
#     # CATEGORICAL IMPUTATION
#     # ==========================
#     for col in cat_cols:
#         method = per_col_map.get(col, global_categorical)

#         if method == 'mode':
#             df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')

#         elif method == 'unknown':
#             df[col] = df[col].fillna('Unknown')

#         elif method == 'group_mode':
#             group_cols = df.select_dtypes(include=[np.number]).columns
#             if len(group_cols) > 0:
#                 df[col] = df.groupby(list(group_cols))[col].transform(
#                     lambda x: x.fillna(x.mode()[0] if not x.mode().empty else x)
#                 )

#         elif method == 'random_forest':
#             train = df[df[col].notna()]
#             test = df[df[col].isna()]
#             if not train.empty and not test.empty:
#                 X_train = pd.get_dummies(train.drop(columns=[col]))
#                 y_train = train[col]
#                 X_test = pd.get_dummies(test.drop(columns=[col]))

#                 model = RandomForestClassifier(n_estimators=50)
#                 model.fit(X_train, y_train)
#                 df.loc[df[col].isna(), col] = model.predict(X_test)

#     # ==========================
#     # NUMERIC IMPUTATION
#     # ==========================
#     for col in num_cols:
#         method = per_col_map.get(col, global_numeric)

#         if method == 'mean':
#             df[col] = df[col].fillna(df[col].mean())

#         elif method == 'median':
#             df[col] = df[col].fillna(df[col].median())

#         elif method == 'zero':
#             df[col] = df[col].fillna(0)

#         elif method == 'group_median':
#             group_cols = df.select_dtypes(exclude=[np.number]).columns
#             if len(group_cols) > 0:
#                 df[col] = df.groupby(list(group_cols))[col].transform(
#                     lambda x: x.fillna(x.median())
#                 )

#         elif method == 'regression':
#             predictors = list(num_cols)
#             if col in predictors:
#                 predictors.remove(col)

#             train = df[df[col].notna()]
#             test = df[df[col].isna()]

#             if predictors and not train.empty and not test.empty:
#                 model = LinearRegression()
#                 model.fit(train[predictors], train[col])
#                 df.loc[df[col].isna(), col] = model.predict(test[predictors])

#         elif method == 'random_forest':
#             predictors = list(num_cols)
#             if col in predictors:
#                 predictors.remove(col)

#             train = df[df[col].notna()]
#             test = df[df[col].isna()]

#             if predictors and not train.empty and not test.empty:
#                 model = RandomForestRegressor(n_estimators=50)
#                 model.fit(train[predictors], train[col])
#                 df.loc[df[col].isna(), col] = model.predict(test[predictors])

#         elif method == 'mice':
#             imputer = IterativeImputer(max_iter=10)
#             df[num_cols] = imputer.fit_transform(df[num_cols])

#     # Global KNN fallback
#     if use_knn and len(num_cols) > 0:
#         scaler = MinMaxScaler()
#         scaled = scaler.fit_transform(df[num_cols])
#         imputer = KNNImputer(n_neighbors=n_neighbors)
#         df[num_cols] = scaler.inverse_transform(imputer.fit_transform(scaled))

#     return df


def impute_missing_values_flexible(
    df,
    global_numeric='none',
    global_categorical='none',
    per_col_map=None,
    use_knn=False,
    n_neighbors=5,
    add_missing_indicator=False,
    report=False
):
    """
    Advanced flexible imputation engine (override-capable).

    per_col_map overrides global strategy.
    """

    df = df.copy()
    per_col_map = per_col_map or {}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    imputation_report = {
        "numeric": {},
        "categorical": {}
    }

    # ====================================================
    # Add Missing Indicators (before imputation)
    # ====================================================
    if add_missing_indicator:
        for col in numeric_cols + categorical_cols:
            if df[col].isna().sum() > 0:
                df[f"{col}_was_missing"] = df[col].isna().astype(int)

    # ====================================================
    # CATEGORICAL IMPUTATION
    # ====================================================
    for col in categorical_cols:

        method = per_col_map.get(col, global_categorical)

        if method in (None, '', 'none'):
            continue

        # ---------- Mode ----------
        if method == 'mode':
            fill_val = df[col].mode()
            fill_val = fill_val[0] if not fill_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

        # ---------- Unknown ----------
        elif method == 'unknown':
            df[col] = df[col].fillna("Unknown")

        # ---------- Group Mode ----------
        elif method == 'group_mode':
            group_cols = [c for c in numeric_cols if c != col]
            if group_cols:
                df[col] = df.groupby(group_cols)[col].transform(
                    lambda x: x.fillna(x.mode()[0] if not x.mode().empty else x)
                )

        # ---------- Random Forest ----------
        elif method == 'random_forest':

            train = df[df[col].notna()]
            test = df[df[col].isna()]

            if not train.empty and not test.empty:

                X_train = pd.get_dummies(train.drop(columns=[col]))
                X_test = pd.get_dummies(test.drop(columns=[col]))

                # Align columns
                X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

                model = RandomForestClassifier(
                    n_estimators=50,
                    random_state=42
                )

                model.fit(X_train, train[col])
                df.loc[df[col].isna(), col] = model.predict(X_test)

        imputation_report["categorical"][col] = method

    # ====================================================
    # NUMERIC IMPUTATION
    # ====================================================
    for col in numeric_cols:

        method = per_col_map.get(col, global_numeric)

        if method in (None, '', 'none'):
            continue

        if df[col].notna().sum() == 0:
            df[col] = df[col].fillna(0)
            continue

        # ---------- Mean ----------
        if method == 'mean':
            df[col] = df[col].fillna(df[col].mean())

        # ---------- Median ----------
        elif method == 'median':
            df[col] = df[col].fillna(df[col].median())

        # ---------- Zero ----------
        elif method == 'zero':
            df[col] = df[col].fillna(0)

        # ---------- Group Median ----------
        elif method == 'group_median':
            group_cols = [c for c in categorical_cols if c != col]
            if group_cols:
                df[col] = df.groupby(group_cols)[col].transform(
                    lambda x: x.fillna(x.median())
                )

        # ---------- Regression ----------
        elif method == 'regression':

            predictors = [c for c in numeric_cols if c != col]

            train = df[df[col].notna()]
            test = df[df[col].isna()]

            if predictors and not train.empty and not test.empty:

                # Remove rows where predictors contain NaN
                train = train.dropna(subset=predictors)

                if len(train) > 5:  # ensure enough rows for regression

                    model = LinearRegression()

                    model.fit(train[predictors], train[col])

                    # Predict only where predictors are available
                    valid_test = test.dropna(subset=predictors)

                    if not valid_test.empty:
                        predictions = model.predict(valid_test[predictors])
                        df.loc[valid_test.index, col] = predictions

                else:
                    # fallback if insufficient data
                    df[col] = df[col].fillna(df[col].median())
        # ---------- Random Forest ----------
        elif method == 'random_forest':

            predictors = [c for c in numeric_cols if c != col]

            train = df[df[col].notna()]
            test = df[df[col].isna()]

            if predictors and not train.empty and not test.empty:

                model = RandomForestRegressor(
                    n_estimators=50,
                    random_state=42
                )

                model.fit(train[predictors], train[col])
                df.loc[df[col].isna(), col] = model.predict(test[predictors])

        # ---------- MICE ----------
        elif method == 'mice':

            imputer = IterativeImputer(
                max_iter=10,
                random_state=42
            )

            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            break  # Run once for all numeric

        imputation_report["numeric"][col] = method

    # ====================================================
    # Global KNN Fallback
    # ====================================================
    if use_knn and numeric_cols:

        knn_cols = [
            c for c in numeric_cols
            if not c.endswith("_was_missing")
            and df[c].nunique() > 2
        ]

        if knn_cols:
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(df[knn_cols])

            imputer = KNNImputer(n_neighbors=n_neighbors)
            imputed = imputer.fit_transform(scaled)

            df[knn_cols] = scaler.inverse_transform(imputed)

    if report:
        return df, imputation_report

    return df

# def detect_and_handle_outliers_flexible(df, global_method='none', per_col_map=None, z_thresh=3):
#     df = df.copy()
#     per_col_map = per_col_map or {}
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     cat_cols = df.select_dtypes(include=['object', 'category']).columns

#     for col in num_cols:
#         method = per_col_map.get(col, global_method)
#         if method == 'zscore':
#             z_scores = np.abs(stats.zscore(df[col], nan_policy='omit'))
#             df.loc[z_scores > z_thresh, col] = np.sign(df.loc[z_scores > z_thresh, col]) * np.percentile(df[col].dropna(), 95)
#         elif method == 'iqr':
#             Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
#             IQR = Q3 - Q1
#             df[col] = np.clip(df[col], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

#     for col in cat_cols:
#         method = per_col_map.get(col, global_method)
#         if method == 'mode':
#             mode_val = df[col].mode()[0] if not df[col].mode().empty else None
#             if mode_val:
#                 rare = df[col].value_counts()[df[col].value_counts() == 1].index
#                 df[col] = df[col].replace(rare, mode_val)
#         elif method == 'frequency':
#             freq_map = df[col].value_counts(normalize=True).to_dict()
#             df[col] = df[col].map(freq_map)
#         elif method == 'rare_category':
#             rare = df[col].value_counts()[df[col].value_counts() < max(2, int(0.01 * len(df)))].index
#             df[col] = df[col].replace(rare, 'Other')

#     return df


def detect_and_handle_outliers_flexible(
    df,
    global_method='none',
    per_col_map=None,
    z_thresh=3,
    iqr_multiplier=1.5,
    contamination=0.05,
    report=False
):
    """
    Advanced flexible outlier handling engine.
    """

    df = df.copy()
    per_col_map = per_col_map or {}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    outlier_report = {
        "numeric": {},
        "categorical": {}
    }

    # =====================================================
    # NUMERIC OUTLIERS
    # =====================================================
    for col in numeric_cols:

        # Skip ID-like columns
        if col.lower() in ("id", "index", "serial", "no"):
            continue

        method = per_col_map.get(col, global_method)

        if method in (None, '', 'none'):
            continue

        # Skip very low variance columns
        if df[col].nunique() <= 3:
            continue

        # ---------- Z-Score ----------
        if method == 'zscore':

            z_scores = np.abs(stats.zscore(df[col], nan_policy='omit'))
            mask = z_scores > z_thresh

            if mask.any():
                cap_value = np.percentile(df[col].dropna(), 95)
                df.loc[mask, col] = np.sign(df.loc[mask, col]) * cap_value

            outlier_report["numeric"][col] = {
                "method": "zscore",
                "count": int(mask.sum())
            }

        # ---------- IQR ----------
        elif method == 'iqr':

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - iqr_multiplier * IQR
            upper = Q3 + iqr_multiplier * IQR

            mask = (df[col] < lower) | (df[col] > upper)

            df[col] = np.clip(df[col], lower, upper)

            outlier_report["numeric"][col] = {
                "method": "iqr",
                "count": int(mask.sum())
            }

        # ---------- Winsorize ----------
        elif method == 'winsorize':

            lower = df[col].quantile(0.05)
            upper = df[col].quantile(0.95)

            mask = (df[col] < lower) | (df[col] > upper)

            df[col] = np.clip(df[col], lower, upper)

            outlier_report["numeric"][col] = {
                "method": "winsorize",
                "count": int(mask.sum())
            }

        # ---------- Isolation Forest ----------
        elif method == 'isolation_forest':

            model = IsolationForest(
                contamination=contamination,
                random_state=42
            )

            preds = model.fit_predict(df[[col]])
            mask = preds == -1

            median_val = df[col].median()
            df.loc[mask, col] = median_val

            outlier_report["numeric"][col] = {
                "method": "isolation_forest",
                "count": int(mask.sum())
            }

    # =====================================================
    # CATEGORICAL OUTLIERS (Rare Category Handling Only)
    # =====================================================
    for col in categorical_cols:

        method = per_col_map.get(col, global_method)

        if method != 'rare_category':
            continue

        threshold = max(2, int(0.01 * len(df)))

        value_counts = df[col].value_counts()
        rare = value_counts[value_counts < threshold].index

        mask = df[col].isin(rare)
        df.loc[mask, col] = "Other"

        outlier_report["categorical"][col] = {
            "method": "rare_category",
            "count": int(mask.sum())
        }

    if report:
        return df, outlier_report

    return df


# def encode_categorical_flexible(df, per_col_map=None, ordinal_mappings=None):
#     df_encoded = df.copy()
#     per_col_map = per_col_map or {}
#     ordinal_mappings = ordinal_mappings or {}
#     cat_cols = df.select_dtypes(include=['object', 'category']).columns

#     for col in cat_cols:
#         method = per_col_map.get(col, 'none')
#         if method == 'ordinal':
#             if col in ordinal_mappings:
#                 order = ordinal_mappings[col]
#                 mapping = {k: i for i, k in enumerate(order)}
#                 df_encoded[col] = df_encoded[col].map(mapping).fillna(0)
#             else:
#                 order = df_encoded[col].value_counts().index
#                 mapping = {k: i for i, k in enumerate(order)}
#                 df_encoded[col] = df_encoded[col].map(mapping).fillna(0)
#         elif method == 'one_hot':
#             dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
#             df_encoded = pd.concat([df_encoded, dummies], axis=1)
#             df_encoded.drop(columns=[col], inplace=True)

#     return df_encoded


def encode_categorical_flexible(
    df,
    per_col_map=None,
    ordinal_mappings=None,
    rare_threshold=0.01,
    drop_first=True,
    report=False
):
    """
    Advanced flexible categorical encoding.
    Only encodes columns specified in per_col_map.
    """

    df_encoded = df.copy()
    per_col_map = per_col_map or {}
    ordinal_mappings = ordinal_mappings or {}

    encoding_report = {}

    categorical_cols = df.select_dtypes(
        include=['object', 'category']
    ).columns.tolist()

    for col in categorical_cols:

        method = per_col_map.get(col, 'none')

        if method in (None, '', 'none'):
            continue

        # =====================================================
        # Rare Category Consolidation (Before Encoding)
        # =====================================================
        value_counts = df_encoded[col].value_counts()
        rare_cutoff = max(2, int(rare_threshold * len(df_encoded)))
        rare_categories = value_counts[value_counts < rare_cutoff].index

        if len(rare_categories) > 0:
            df_encoded.loc[df_encoded[col].isin(rare_categories), col] = "Other"

        # =====================================================
        # ORDINAL ENCODING
        # =====================================================
        if method == 'ordinal':

            if col in ordinal_mappings:
                order = ordinal_mappings[col]
            else:
                order = df_encoded[col].value_counts().index.tolist()

            mapping = {k: i for i, k in enumerate(order)}
            df_encoded[col] = df_encoded[col].map(mapping).fillna(0)

            encoding_report[col] = {
                "method": "ordinal",
                "categories": len(mapping)
            }

        # =====================================================
        # ONE HOT ENCODING
        # =====================================================
        elif method == 'one_hot':

            unique_vals = df_encoded[col].nunique()

            # Binary optimization
            if unique_vals == 2:
                df_encoded[col] = (
                    df_encoded[col]
                    .astype('category')
                    .cat.codes
                )
                encoding_report[col] = {
                    "method": "binary",
                    "categories": 2
                }

            else:
                dummies = pd.get_dummies(
                    df_encoded[col],
                    prefix=col,
                    drop_first=drop_first
                )

                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded.drop(columns=[col], inplace=True)

                encoding_report[col] = {
                    "method": "one_hot",
                    "new_columns": len(dummies.columns)
                }

        # =====================================================
        # FREQUENCY ENCODING
        # =====================================================
        elif method == 'frequency':

            freq_map = df_encoded[col].value_counts(normalize=True).to_dict()
            df_encoded[col] = df_encoded[col].map(freq_map)

            encoding_report[col] = {
                "method": "frequency",
                "categories": len(freq_map)
            }

        # =====================================================
        # TARGET ENCODING (Future Expandable)
        # =====================================================
        # Placeholder for later integration

    # Convert bool → int
    bool_cols = df_encoded.select_dtypes(include=['bool']).columns
    if len(bool_cols) > 0:
        df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    if report:
        return df_encoded, encoding_report

    return df_encoded


# def scale_numerical_flexible(df, global_method='none', per_col_map=None):
#     """
#     Safely scales numeric columns based on either global or per-column settings.
#     Skips scaling entirely if 'none' or empty values are selected.
#     """
#     per_col_map = per_col_map or {}
#     df_scaled = df.copy()

#     # 🧩 Guard 1: Skip if user did not select scaling anywhere
#     if (not global_method or global_method.lower() == "none") and all(
#         (v is None) or (str(v).lower() in ["", "none"]) for v in per_col_map.values()
#     ):
#         print("⚙️ Skipping scaling (no method selected)")
#         return df

#     # Identify numeric columns, but skip ID-like and dummy columns
#     num_cols = [
#         c for c in df.select_dtypes(include=[np.number]).columns
#         if c.lower() not in ("id", "index", "serial", "no")
#         and not any(c.endswith(suffix) for suffix in ["_Male", "_Female", "_Yes", "_No"])
#     ]

#     for col in num_cols:
#         method = per_col_map.get(col, global_method)
#         if not method or str(method).lower() == "none":
#             continue

#         try:
#             if method == "standard":
#                 scaler = StandardScaler()
#                 df_scaled[[col]] = scaler.fit_transform(df_scaled[[col]])
#             elif method == "minmax":
#                 scaler = MinMaxScaler()
#                 df_scaled[[col]] = scaler.fit_transform(df_scaled[[col]])
#             else:
#                 print(f"⚠️ Unknown scaling method '{method}' for column '{col}' — skipping")
#         except Exception as e:
#             print(f"⚠️ Scaling error on '{col}': {e}")

#     print("✅ Scaling completed only for columns:", [
#         c for c in num_cols if per_col_map.get(c, global_method) not in ("none", None, "")
#     ])

#     return df_scaled


def scale_numerical_flexible(
    df,
    global_method='none',
    per_col_map=None,
    report=False
):
    """
    Advanced flexible scaling engine.
    Only scales columns where method is explicitly defined
    via per_col_map or global_method.
    """

    df_scaled = df.copy()
    per_col_map = per_col_map or {}

    scaling_report = {}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Determine if scaling is globally disabled
    if (
        (not global_method or global_method.lower() == "none")
        and not any(
            v and str(v).lower() != "none"
            for v in per_col_map.values()
        )
    ):
        if report:
            return df_scaled, scaling_report
        return df_scaled

    for col in numeric_cols:

        # Skip ID-like columns
        if col.lower() in ("id", "index", "serial", "no"):
            continue

        method = per_col_map.get(col, global_method)

        if method in (None, "", "none"):
            continue

        # Skip binary columns (0/1 only)
        unique_vals = df_scaled[col].dropna().unique()
        if set(unique_vals).issubset({0, 1}) and len(unique_vals) <= 2:
            continue

        # Skip very low variance columns
        if df_scaled[col].nunique() <= 2:
            continue

        # Choose scaler
        if method == "standard":
            scaler = StandardScaler()

        elif method == "minmax":
            scaler = MinMaxScaler()

        elif method == "robust":
            scaler = RobustScaler()

        else:
            continue  # unknown method → skip silently

        try:
            df_scaled[[col]] = scaler.fit_transform(df_scaled[[col]])

            scaling_report[col] = {
                "method": method,
                "min": float(df_scaled[col].min()),
                "max": float(df_scaled[col].max())
            }

        except Exception:
            continue  # skip safely

    if report:
        return df_scaled, scaling_report

    return df_scaled
