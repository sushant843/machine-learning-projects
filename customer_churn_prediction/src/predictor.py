"""Model loading and inference using the persisted XGBoost pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.utils import CONFIG_PATH, MODEL_PATH


@st.cache_resource(show_spinner=False)
def load_model_and_config(
    model_path: Path = MODEL_PATH,
    config_path: Path = CONFIG_PATH,
) -> tuple[Any, dict[str, Any]]:
    """
    Load the saved Joblib pipeline and JSON configuration once per session.

    Raises explicit errors if artifacts are missing or structurally inconsistent.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{model_path}'. "
            "Run the model training notebook first or ensure 'models/churn_pipeline.joblib' is present."
        )
    if not config_path.exists():
        raise FileNotFoundError(
            f"Model configuration file not found at '{config_path}'. "
            "Ensure 'models/model_config.json' is present."
        )

    pipeline = joblib.load(model_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if "selected_threshold" not in config:
        raise KeyError("Configuration file is missing required key 'selected_threshold'.")
    if "feature_columns" not in config:
        raise KeyError("Configuration file is missing required key 'feature_columns'.")

    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Loaded model artifact does not expose 'predict_proba'.")

    if hasattr(pipeline, "named_steps") and "preprocessor" in pipeline.named_steps:
        preprocessor = pipeline.named_steps["preprocessor"]
        if hasattr(preprocessor, "feature_names_in_"):
            expected = list(preprocessor.feature_names_in_)
            if expected != list(config["feature_columns"]):
                raise ValueError(
                    f"Schema mismatch between pipeline ({expected}) and config ({config['feature_columns']})."
                )

    return pipeline, config


def get_classification_threshold(config: dict[str, Any]) -> float:
    """Return the configured probability classification threshold."""
    return float(config["selected_threshold"])


def predict_single_customer(
    customer_df: pd.DataFrame,
    pipeline: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Predict churn probability and risk classification for a single customer DataFrame.

    Passes raw features directly to the persisted pipeline without external preprocessing.
    """
    feature_columns = list(config["feature_columns"])
    threshold = get_classification_threshold(config)

    aligned_df = customer_df[feature_columns].copy()
    probability = float(pipeline.predict_proba(aligned_df)[0, 1])
    predicted_class = int(probability >= threshold)
    risk_level = "High Risk" if predicted_class == 1 else "Low Risk"

    return {
        "probability": probability,
        "predicted_class": predicted_class,
        "risk_level": risk_level,
        "threshold": threshold,
    }


def predict_batch_customers(
    original_df: pd.DataFrame,
    model_input_df: pd.DataFrame,
    pipeline: Any,
    config: dict[str, Any],
) -> pd.DataFrame:
    """
    Run vectorized batch inference on validated customer records.

    Preserves all original uploaded columns and appends prediction outputs.
    """
    feature_columns = list(config["feature_columns"])
    threshold = get_classification_threshold(config)

    aligned_df = model_input_df[feature_columns].copy()
    probabilities = pipeline.predict_proba(aligned_df)[:, 1].astype(float)
    predicted_classes = (probabilities >= threshold).astype(int)
    risk_levels = np.where(predicted_classes == 1, "High Risk", "Low Risk")

    results_df = original_df.copy()
    results_df["Churn_Probability"] = np.round(probabilities, 6)
    results_df["Predicted_Exited"] = predicted_classes
    results_df["Risk_Level"] = risk_levels
    return results_df
