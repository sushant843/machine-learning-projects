"""Core Page 3: Batch CSV Upload & Customer Churn Risk Explorer."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predictor import get_classification_threshold, load_model_and_config, predict_batch_customers
from src.utils import (
    APP_TITLE,
    apply_minimal_theme,
    load_demo_dataset,
    render_page_header,
    render_sidebar_model_info,
)
from src.validation import validate_dataframe

st.set_page_config(
    page_title=f"Customer Risk Explorer | {APP_TITLE}",
    layout="wide",
)
apply_minimal_theme()

try:
    pipeline, config = load_model_and_config()
except Exception as exc:
    st.error(f"Unable to load trained churn model: {exc}")
    st.stop()

threshold = get_classification_threshold(config)
render_sidebar_model_info(config)

render_page_header(
    "Customer Risk Explorer",
    "Upload a customer CSV file to validate records, compute batch churn probabilities, filter high-risk accounts, and download results.",
)

# Schema guide + optional sample CSV download
with st.expander("Required CSV Schema & Sample Template"):
    st.markdown(
        f"Your CSV must contain these **10 input features**: `{'`, `'.join(config['feature_columns'])}`.\n\n"
        "Optional columns such as `CustomerId` or `Surname` are preserved in the results table and download, "
        "while `RowNumber`, `CustomerId`, `Surname`, and `Exited` are never passed into the model."
    )
    try:
        demo_df = load_demo_dataset()
        sample_cols = ["CustomerId", *config["feature_columns"]]
        sample_csv_bytes = demo_df[sample_cols].head(10).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Sample Input CSV (10 Records)",
            data=sample_csv_bytes,
            file_name="sample_churn_customers.csv",
            mime="text/csv",
        )
    except Exception:
        pass

# A. CSV Upload
uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file above to score customer churn risk in batch.")
    st.stop()

try:
    uploaded_df = pd.read_csv(uploaded_file)
except pd.errors.EmptyDataError:
    st.error("The uploaded CSV file is empty. Please upload a non-empty CSV with column headers and customer rows.")
    st.stop()
except UnicodeDecodeError:
    st.error("Unable to decode the CSV file as UTF-8. Please save the file with UTF-8 encoding and try again.")
    st.stop()
except Exception as exc:
    st.error(f"Failed to read uploaded CSV file: {exc}")
    st.stop()

# B. Input Validation
validation = validate_dataframe(uploaded_df, config=config, pipeline=pipeline)

if not validation.is_valid:
    for err in validation.errors:
        st.error(err)
    if not validation.invalid_rows_df.empty:
        st.markdown("**Invalid Rows & Fields Detected**")
        st.dataframe(validation.invalid_rows_df.head(200), width="stretch", hide_index=True)
        if len(validation.invalid_rows_df) > 200:
            st.caption(f"Showing first 200 of {len(validation.invalid_rows_df):,} validation issues.")
    st.stop()

for warn in validation.warnings:
    st.warning(warn)

# C. Batch Prediction
results_df = predict_batch_customers(
    original_df=uploaded_df,
    model_input_df=validation.model_input_df,
    pipeline=pipeline,
    config=config,
)

# Sort descending by churn probability by default
results_df = results_df.sort_values("Churn_Probability", ascending=False).reset_index(drop=True)

total_customers = int(len(results_df))
high_risk_count = int((results_df["Risk_Level"] == "High Risk").sum())
low_risk_count = int((results_df["Risk_Level"] == "Low Risk").sum())
avg_prob = float(results_df["Churn_Probability"].mean()) * 100.0

# D. Results Overview
st.subheader("Batch Scoring Summary")
s1, s2, s3, s4 = st.columns(4)
s1.metric("Total Uploaded Customers", f"{total_customers:,}")
s2.metric("High-Risk Customers", f"{high_risk_count:,}")
s3.metric("Low-Risk Customers", f"{low_risk_count:,}")
s4.metric("Avg. Estimated Churn Prob.", f"{avg_prob:.2f}%")

st.caption(
    f"Risk classification applied using configured threshold `t = {threshold:.2f}` ({threshold * 100:.0f}%). "
    "Results represent model-estimated probabilities, not certainties."
)

# E. Interactive Risk Table
st.subheader("Customer Risk Table")
f1, f2, f3 = st.columns([1.2, 1.5, 1])

with f1:
    risk_filter = st.multiselect(
        "Filter by Risk Level",
        options=["High Risk", "Low Risk"],
        default=["High Risk", "Low Risk"],
    )

with f2:
    search_query = st.text_input(
        "Search Customer Records",
        placeholder="Filter by CustomerId, Geography, Gender, or any value...",
    ).strip()

with f3:
    sort_order = st.selectbox(
        "Sort Order (by Churn Probability)",
        options=["Highest Risk First (Descending)", "Lowest Risk First (Ascending)"],
        index=0,
    )

filtered_results = results_df[results_df["Risk_Level"].isin(risk_filter)].copy()

if search_query:
    query_lower = search_query.lower()
    row_text = filtered_results.astype(str).agg(" ".join, axis=1).str.lower()
    filtered_results = filtered_results[row_text.str.contains(query_lower, regex=False)]

ascending = sort_order.startswith("Lowest")
filtered_results = filtered_results.sort_values("Churn_Probability", ascending=ascending).reset_index(drop=True)

st.caption(f"Displaying {len(filtered_results):,} of {total_customers:,} scored customers.")

display_df = filtered_results.copy()
display_df["Churn_Probability (%)"] = (display_df["Churn_Probability"] * 100.0).round(2)

st.dataframe(display_df, width="stretch", hide_index=True)

# F. Download Results
st.markdown("---")
csv_output = results_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Full Prediction Results (CSV)",
    data=csv_output,
    file_name="churn_risk_predictions.csv",
    mime="text/csv",
    type="primary",
)
