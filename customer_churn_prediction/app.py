"""Main entry point for the Bank Customer Churn Intelligence Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predictor import get_classification_threshold, load_model_and_config
from src.utils import (
    APP_SUBTITLE,
    APP_TITLE,
    apply_minimal_theme,
    render_page_header,
    render_sidebar_model_info,
)

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_minimal_theme()

try:
    pipeline, config = load_model_and_config()
except Exception as exc:
    st.error(f"Application initialization failed: {exc}")
    st.stop()

threshold = get_classification_threshold(config)
render_sidebar_model_info(config)

render_page_header(APP_TITLE, APP_SUBTITLE)

st.markdown(
    "This platform pairs historical retail banking churn analytics with a pre-trained "
    "XGBoost classification pipeline (`models/churn_pipeline.joblib`) to support retention review."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 1. Executive Dashboard")
    st.caption(
        "Explore customer churn rates across geography, age groups, product holdings, "
        "and member activity in the demonstration dataset."
    )
    st.page_link("pages/1_Executive_Dashboard.py", label="Open Executive Dashboard")

with col2:
    st.markdown("#### 2. Individual Customer Prediction")
    st.caption(
        "Enter 10 customer attributes to generate a model-estimated churn probability, "
        "risk classification, and local SHAP explanation."
    )
    st.page_link("pages/2_Customer_Prediction.py", label="Open Customer Prediction")

with col3:
    st.markdown("#### 3. Customer Risk Explorer")
    st.caption(
        "Upload a customer CSV file, validate schema compliance, score churn risk in batch, "
        "and export prioritized results."
    )
    st.page_link("pages/3_Customer_Risk_Explorer.py", label="Open Risk Explorer")

st.markdown("---")
st.subheader("Documented Model Reference")
st.caption(
    "The metrics below summarize the documented offline evaluation of the persisted XGBoost pipeline "
    "(8,000 training rows, 2,000 untouched test rows, 5-fold StratifiedKFold CV)."
)

test_metrics = config.get("test_metrics_selected_threshold", {})
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Active Threshold", f"{threshold * 100:.0f}% ({threshold:.2f})")
m2.metric("Test ROC-AUC", f"{test_metrics.get('ROC-AUC', 0):.4f}")
m3.metric("Test PR-AUC", f"{test_metrics.get('PR-AUC', 0):.4f}")
m4.metric("Test F1 (t=0.41)", f"{test_metrics.get('F1-Score', 0):.4f}")
m5.metric("Test Recall / Precision", f"{test_metrics.get('Recall', 0):.2%} / {test_metrics.get('Precision', 0):.2%}")

st.markdown("---")
st.subheader("Expected Model Input Schema (10 Features)")

schema_df = pd.DataFrame([
    {"Feature": "CreditScore", "Category": "Numeric", "Description": "Customer credit score"},
    {"Feature": "Geography", "Category": "Categorical", "Description": "Country of residence (France, Germany, Spain)"},
    {"Feature": "Gender", "Category": "Categorical", "Description": "Customer gender (Female, Male)"},
    {"Feature": "Age", "Category": "Numeric", "Description": "Customer age in years"},
    {"Feature": "Tenure", "Category": "Numeric", "Description": "Years as a customer of the bank"},
    {"Feature": "Balance", "Category": "Numeric", "Description": "Current account balance"},
    {"Feature": "NumOfProducts", "Category": "Numeric", "Description": "Number of bank products held"},
    {"Feature": "HasCrCard", "Category": "Binary (0/1)", "Description": "Credit card ownership flag (1 = Yes, 0 = No)"},
    {"Feature": "IsActiveMember", "Category": "Binary (0/1)", "Description": "Active member flag (1 = Yes, 0 = No)"},
    {"Feature": "EstimatedSalary", "Category": "Numeric", "Description": "Estimated annual salary"},
])
st.dataframe(schema_df, width="stretch", hide_index=True)

st.info(
    "Responsible Use Note: Model outputs are statistical risk estimates derived from historical demonstration data "
    "(`Churn_Modelling.csv`), not live bank account records or deterministic guarantees."
)
