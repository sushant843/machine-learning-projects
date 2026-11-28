"""Optional local SHAP explainability for individual customer predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

FEATURE_DISPLAY_NAMES = {
    "CreditScore": "Credit Score",
    "Age": "Age",
    "Tenure": "Tenure (Years)",
    "Balance": "Account Balance",
    "NumOfProducts": "Number of Products",
    "EstimatedSalary": "Estimated Salary",
    "Geography_France": "Geography: France",
    "Geography_Germany": "Geography: Germany",
    "Geography_Spain": "Geography: Spain",
    "Gender_Female": "Gender: Female",
    "Gender_Male": "Gender: Male",
    "HasCrCard": "Has Credit Card",
    "IsActiveMember": "Is Active Member",
}


@st.cache_resource(show_spinner=False)
def load_shap_explainer(_pipeline: Any) -> tuple[Any | None, str | None]:
    """
    Initialize a SHAP TreeExplainer for the saved classifier.

    Returns (explainer, None) on success, or (None, reason) if unsupported.
    """
    try:
        import shap
    except Exception as exc:
        return None, f"SHAP library unavailable ({exc})."

    try:
        classifier = _pipeline.named_steps["classifier"]
        explainer = shap.TreeExplainer(classifier)
        return explainer, None
    except Exception as exc:
        return None, f"SHAP explainer could not be initialized for this model ({exc})."


def _format_feature_context(feature_name: str, raw_row: pd.Series) -> str:
    """Map transformed feature name to a human-readable label with raw input context."""
    pretty = FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)
    if feature_name in raw_row.index:
        val = raw_row[feature_name]
        if feature_name in {"Balance", "EstimatedSalary"}:
            return f"{pretty} ({float(val):,.2f})"
        if feature_name in {"HasCrCard", "IsActiveMember"}:
            return f"{pretty} ({'Yes' if int(val) == 1 else 'No'})"
        return f"{pretty} ({int(val) if float(val).is_integer() else val})"
    if feature_name.startswith("Geography_"):
        return f"{pretty} (Selected: {raw_row['Geography']})"
    if feature_name.startswith("Gender_"):
        return f"{pretty} (Selected: {raw_row['Gender']})"
    return pretty


def explain_single_prediction(
    customer_df: pd.DataFrame,
    pipeline: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Compute local SHAP contributions for a single raw customer record.

    Returns a status dict so callers degrade gracefully if SHAP is unavailable.
    """
    explainer, err = load_shap_explainer(pipeline)
    if explainer is None:
        return {"available": False, "error": err}

    try:
        feature_columns = list(config["feature_columns"])
        aligned_df = customer_df[feature_columns].copy()

        preprocessor = pipeline.named_steps["preprocessor"]
        transformed = preprocessor.transform(aligned_df)
        transformed_names = list(preprocessor.get_feature_names_out())

        raw_shap = explainer(transformed)
        if raw_shap.values.ndim == 3:
            shap_values = np.asarray(raw_shap.values[0, :, 1], dtype=float)
            base_value = float(np.asarray(raw_shap.base_values)[0, 1])
        else:
            shap_values = np.asarray(raw_shap.values[0], dtype=float)
            base_value = float(np.ravel(raw_shap.base_values)[0])

        raw_row = aligned_df.iloc[0]
        rows = []
        for feat_name, shap_val in zip(transformed_names, shap_values):
            rows.append({
                "Feature": feat_name,
                "Feature_Context": _format_feature_context(feat_name, raw_row),
                "SHAP_Impact": float(shap_val),
                "Abs_Impact": float(abs(shap_val)),
                "Direction": "Increases Risk" if shap_val > 0 else ("Decreases Risk" if shap_val < 0 else "Neutral"),
            })

        explanation_df = (
            pd.DataFrame(rows)
            .sort_values("Abs_Impact", ascending=False)
            .reset_index(drop=True)
        )
        increasing_df = explanation_df[explanation_df["SHAP_Impact"] > 0].copy()
        decreasing_df = explanation_df[explanation_df["SHAP_Impact"] < 0].copy()

        return {
            "available": True,
            "error": None,
            "base_value": base_value,
            "prediction_log_odds": base_value + float(np.sum(shap_values)),
            "explanation_df": explanation_df,
            "increasing_df": increasing_df,
            "decreasing_df": decreasing_df,
        }
    except Exception as exc:
        return {
            "available": False,
            "error": f"Failed to generate local SHAP explanation ({exc}).",
        }
