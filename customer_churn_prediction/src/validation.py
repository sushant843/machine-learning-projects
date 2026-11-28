"""Input validation and schema preparation for individual and batch churn prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_FEATURE_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "Geography",
    "Gender",
    "HasCrCard",
    "IsActiveMember",
]

NUMERICAL_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]
CATEGORICAL_COLUMNS = ["Geography", "Gender"]
BINARY_COLUMNS = ["HasCrCard", "IsActiveMember"]

KNOWN_CATEGORIES = {
    "Geography": ["France", "Germany", "Spain"],
    "Gender": ["Female", "Male"],
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "CreditScore": (1.0, 1000.0),
    "Age": (18.0, 120.0),
    "Tenure": (0.0, 100.0),
    "Balance": (0.0, 1e9),
    "NumOfProducts": (1.0, 50.0),
    "EstimatedSalary": (0.0, 1e9),
}


@dataclass
class ValidationResult:
    """Structured result for batch or single-record input validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    invalid_rows_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_input_df: pd.DataFrame | None = None


def get_supported_categories(pipeline: Any | None = None) -> dict[str, list[str]]:
    """Extract known categorical values from the persisted OneHotEncoder if available."""
    if pipeline is not None and hasattr(pipeline, "named_steps"):
        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor is not None and hasattr(preprocessor, "named_transformers_"):
            cat_encoder = preprocessor.named_transformers_.get("cat")
            if cat_encoder is not None and hasattr(cat_encoder, "categories_"):
                return {
                    col: [str(v) for v in cats]
                    for col, cats in zip(CATEGORICAL_COLUMNS, cat_encoder.categories_)
                }
    return {k: list(v) for k, v in KNOWN_CATEGORIES.items()}


def _is_missing_series(series: pd.Series) -> pd.Series:
    """Detect NaN/None or blank whitespace strings without mutating the source series."""
    is_na = series.isna()
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        stripped = series.astype(str).str.strip()
        is_blank = (~is_na) & (stripped == "")
        return is_na | is_blank
    return is_na


def _parse_strict_numeric(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse numeric values strictly (rejecting booleans and non-numeric strings)."""
    missing_mask = _is_missing_series(series)
    is_bool = pd.Series(False, index=series.index)
    if pd.api.types.is_bool_dtype(series):
        is_bool[:] = True
    elif series.dtype == object or pd.api.types.is_string_dtype(series):
        lowered = series.astype(str).str.strip().str.lower()
        is_bool = (~missing_mask) & lowered.isin(["true", "false"])

    parsed = pd.to_numeric(series, errors="coerce")
    invalid_parse = (~missing_mask) & (is_bool | parsed.isna() | ~np.isfinite(parsed))
    return parsed, invalid_parse


def validate_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    pipeline: Any | None = None,
) -> ValidationResult:
    """
    Validate an uploaded or constructed customer DataFrame against the model schema.

    Never discards invalid rows or silently alters user values.
    """
    feature_columns = list(
        config["feature_columns"] if config and "feature_columns" in config else EXPECTED_FEATURE_COLUMNS
    )
    numerical_cols = list(
        config["numerical_features"] if config and "numerical_features" in config else NUMERICAL_COLUMNS
    )
    categorical_cols = list(
        config["categorical_features"] if config and "categorical_features" in config else CATEGORICAL_COLUMNS
    )
    binary_cols = list(
        config["binary_features"] if config and "binary_features" in config else BINARY_COLUMNS
    )

    errors: list[str] = []
    warnings: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame):
        return ValidationResult(is_valid=False, errors=["Uploaded data could not be read as a table."])

    if df.columns.duplicated().any():
        dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
        return ValidationResult(
            is_valid=False,
            errors=[f"Duplicate column names detected: {dup_cols}. Please provide unique column headers."],
        )

    if len(df) == 0:
        return ValidationResult(
            is_valid=False,
            errors=["The uploaded CSV contains 0 customer rows. Upload a file with at least one customer record."],
        )

    missing_cols = [col for col in feature_columns if col not in df.columns]
    if missing_cols:
        return ValidationResult(
            is_valid=False,
            errors=[
                f"Missing required column(s): {', '.join(missing_cols)}. "
                f"Expected features: {', '.join(feature_columns)}."
            ],
        )

    invalid_issues: list[dict[str, Any]] = []
    prepared: dict[str, pd.Series] = {}
    supported_categories = get_supported_categories(pipeline)

    # 1. Numerical columns validation
    for col in numerical_cols:
        series = df[col]
        missing_mask = _is_missing_series(series)
        for idx in df.index[missing_mask]:
            invalid_issues.append({
                "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                "Column": col,
                "Value": repr(series.loc[idx]),
                "Issue": "Missing numerical value",
            })

        parsed, invalid_parse = _parse_strict_numeric(series)
        for idx in df.index[invalid_parse]:
            invalid_issues.append({
                "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                "Column": col,
                "Value": repr(series.loc[idx]),
                "Issue": "Invalid non-numeric or non-finite value",
            })

        if col in NUMERIC_BOUNDS:
            low, high = NUMERIC_BOUNDS[col]
            out_of_bounds = (~missing_mask) & (~invalid_parse) & ((parsed < low) | (parsed > high))
            for idx in df.index[out_of_bounds]:
                invalid_issues.append({
                    "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                    "Column": col,
                    "Value": repr(series.loc[idx]),
                    "Issue": f"Out of expected range [{low:g}, {high:g}]",
                })

        prepared[col] = parsed

    # 2. Binary columns validation
    for col in binary_cols:
        series = df[col]
        missing_mask = _is_missing_series(series)
        for idx in df.index[missing_mask]:
            invalid_issues.append({
                "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                "Column": col,
                "Value": repr(series.loc[idx]),
                "Issue": "Missing binary value (expected 0 or 1)",
            })

        parsed, invalid_parse = _parse_strict_numeric(series)
        non_binary = (~missing_mask) & (~invalid_parse) & (~parsed.isin([0, 1]))
        bad_mask = invalid_parse | non_binary
        for idx in df.index[bad_mask]:
            invalid_issues.append({
                "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                "Column": col,
                "Value": repr(series.loc[idx]),
                "Issue": "Invalid binary value (expected 0 or 1)",
            })

        if not (missing_mask.any() or bad_mask.any()):
            prepared[col] = parsed.astype(int)
        else:
            prepared[col] = parsed

    # 3. Categorical columns validation
    for col in categorical_cols:
        series = df[col]
        missing_mask = _is_missing_series(series)
        for idx in df.index[missing_mask]:
            invalid_issues.append({
                "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                "Column": col,
                "Value": repr(series.loc[idx]),
                "Issue": "Missing categorical value",
            })

        # Flag purely numeric values in categorical columns
        numeric_probe, _ = _parse_strict_numeric(series)
        looks_numeric = (~missing_mask) & numeric_probe.notna()
        for idx in df.index[looks_numeric]:
            invalid_issues.append({
                "Row (1-based)": int(idx) + 1 if isinstance(idx, (int, np.integer)) else str(idx),
                "Column": col,
                "Value": repr(series.loc[idx]),
                "Issue": f"Expected text category ({', '.join(supported_categories.get(col, []))}), got numeric value",
            })

        str_values = series.astype(str)
        known_vals = set(supported_categories.get(col, []))
        valid_text_mask = (~missing_mask) & (~looks_numeric)
        unseen_vals = sorted(set(str_values[valid_text_mask]) - known_vals)
        if unseen_vals:
            warnings.append(
                f"Column '{col}' contains unseen category value(s) {unseen_vals} outside the training categories "
                f"{sorted(known_vals)}. The saved OneHotEncoder(handle_unknown='ignore') handles these safely, "
                "though predictions for unseen categories carry higher uncertainty."
            )

        prepared[col] = str_values

    if invalid_issues:
        invalid_rows_df = pd.DataFrame(invalid_issues)
        col_summary = invalid_rows_df.groupby("Column")["Issue"].count().to_dict()
        errors.append(
            f"Validation failed with {len(invalid_rows_df)} cell issue(s) across columns: {col_summary}. "
            "Fix the highlighted rows below before running predictions."
        )
        return ValidationResult(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            invalid_rows_df=invalid_rows_df,
            model_input_df=None,
        )

    model_input_df = pd.DataFrame(prepared, index=df.index)[feature_columns]
    return ValidationResult(
        is_valid=True,
        errors=[],
        warnings=warnings,
        invalid_rows_df=pd.DataFrame(),
        model_input_df=model_input_df,
    )


def validate_single_customer(
    customer_data: dict[str, Any],
    config: dict[str, Any] | None = None,
    pipeline: Any | None = None,
) -> ValidationResult:
    """Validate single-customer form inputs into a schema-ordered 1-row DataFrame."""
    raw_df = pd.DataFrame([customer_data])
    return validate_dataframe(raw_df, config=config, pipeline=pipeline)
