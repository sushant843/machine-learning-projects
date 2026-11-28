"""Core Page 2: Individual Customer Churn Prediction & Local SHAP Explanation."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.explainability import explain_single_prediction
from src.predictor import load_model_and_config, predict_single_customer
from src.utils import (
    ACCENT_BLUE,
    APP_TITLE,
    RISK_HIGH_COLOR,
    apply_minimal_theme,
    apply_plotly_minimal_layout,
    render_page_header,
    render_sidebar_model_info,
)
from src.validation import get_supported_categories, validate_single_customer

st.set_page_config(
    page_title=f"Customer Prediction | {APP_TITLE}",
    layout="wide",
)
apply_minimal_theme()

try:
    pipeline, config = load_model_and_config()
except Exception as exc:
    st.error(f"Unable to load trained churn model: {exc}")
    st.stop()

supported_cats = get_supported_categories(pipeline)

DEFAULT_INPUTS = {
    "pred_age": 42,
    "pred_gender": "Female",
    "pred_geography": "France",
    "pred_credit_score": 650,
    "pred_tenure": 5,
    "pred_balance": 75000.0,
    "pred_num_products": 1,
    "pred_has_cr_card": 1,
    "pred_is_active": 1,
    "pred_estimated_salary": 100000.0,
}

for key, default_val in DEFAULT_INPUTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

if "last_single_prediction" not in st.session_state:
    st.session_state["last_single_prediction"] = None


def reset_customer_form() -> None:
    """Reset all form fields and clear prior prediction output."""
    for key, default_val in DEFAULT_INPUTS.items():
        st.session_state[key] = default_val
    st.session_state["last_single_prediction"] = None


render_sidebar_model_info(config)
render_page_header(
    "Individual Customer Prediction",
    "Enter customer details to obtain a model-estimated churn probability, risk classification, and local feature attribution.",
)

# A. Input Form
with st.form("customer_prediction_form", clear_on_submit=False):
    col_personal, col_banking = st.columns(2)

    with col_personal:
        st.subheader("Personal Information")
        age = st.number_input(
            "Age (Years)",
            min_value=18,
            max_value=120,
            step=1,
            key="pred_age",
        )
        gender = st.selectbox(
            "Gender",
            options=supported_cats.get("Gender", ["Female", "Male"]),
            key="pred_gender",
        )
        geography = st.selectbox(
            "Geography",
            options=supported_cats.get("Geography", ["France", "Germany", "Spain"]),
            key="pred_geography",
        )

    with col_banking:
        st.subheader("Banking Information")
        b1, b2 = st.columns(2)
        with b1:
            credit_score = st.number_input(
                "Credit Score",
                min_value=1,
                max_value=1000,
                step=1,
                key="pred_credit_score",
            )
            tenure = st.number_input(
                "Tenure (Years)",
                min_value=0,
                max_value=100,
                step=1,
                key="pred_tenure",
            )
            num_products = st.number_input(
                "Number of Products",
                min_value=1,
                max_value=50,
                step=1,
                key="pred_num_products",
            )
            has_cr_card = st.selectbox(
                "Has Credit Card (HasCrCard)",
                options=[1, 0],
                format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                key="pred_has_cr_card",
            )

        with b2:
            balance = st.number_input(
                "Account Balance",
                min_value=0.0,
                max_value=1_000_000_000.0,
                step=1000.0,
                format="%.2f",
                key="pred_balance",
            )
            estimated_salary = st.number_input(
                "Estimated Annual Salary",
                min_value=0.0,
                max_value=1_000_000_000.0,
                step=1000.0,
                format="%.2f",
                key="pred_estimated_salary",
            )
            is_active = st.selectbox(
                "Active Member (IsActiveMember)",
                options=[1, 0],
                format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                key="pred_is_active",
            )

    submitted = st.form_submit_button("Predict Churn Risk", type="primary")

# E. Reset Functionality
st.button("Reset to Defaults", on_click=reset_customer_form)

# B. Prediction Logic
if submitted:
    customer_payload = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": estimated_salary,
    }

    validation = validate_single_customer(customer_payload, config=config, pipeline=pipeline)
    if not validation.is_valid:
        for err in validation.errors:
            st.error(err)
        st.session_state["last_single_prediction"] = None
    else:
        for warn in validation.warnings:
            st.warning(warn)

        pred_result = predict_single_customer(validation.model_input_df, pipeline, config)
        explanation = explain_single_prediction(validation.model_input_df, pipeline, config)
        st.session_state["last_single_prediction"] = {
            "customer_df": validation.model_input_df,
            "result": pred_result,
            "explanation": explanation,
        }

# C. Prediction Results & D. Prediction Explanation
stored = st.session_state.get("last_single_prediction")
if stored is not None:
    res = stored["result"]
    prob = res["probability"]
    threshold = res["threshold"]
    is_high = res["predicted_class"] == 1
    badge_class = "risk-badge-high" if is_high else "risk-badge-low"
    badge_text = "HIGH RISK" if is_high else "LOW RISK"

    st.markdown("---")
    st.subheader("Prediction Results")

    r_col1, r_col2 = st.columns([1.2, 1])
    with r_col1:
        st.markdown(
            f"""
            <div class="risk-card">
                <p class="small-caption" style="margin-bottom: 0.25rem;">Model-Estimated Churn Probability</p>
                <p style="font-size: 2.25rem; font-weight: 700; color: #0F172A; margin: 0 0 0.5rem 0;">
                    {prob * 100:.1f}%
                </p>
                <span class="{badge_class}">{badge_text}</span>
                <p class="small-caption" style="margin-top: 0.75rem; margin-bottom: 0;">
                    Selected Classification Threshold: <strong>{threshold * 100:.0f}%</strong> ({threshold:.2f})
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.progress(min(max(prob, 0.0), 1.0))

    with r_col2:
        m1, m2 = st.columns(2)
        m1.metric("Predicted Class", f"{res['predicted_class']} ({'Churned' if is_high else 'Retained'})")
        m2.metric("Risk Classification", res["risk_level"])
        st.caption(
            "Important: This score is a model-estimated probability derived from historical patterns "
            "and does not represent certainty."
        )

    st.markdown("---")
    st.subheader("Local Prediction Explanation (SHAP)")
    exp = stored["explanation"]

    if not exp.get("available"):
        st.info(
            f"Local SHAP explanation is currently unavailable: {exp.get('error', 'Unknown reason')}. "
            "Churn prediction above remains fully operational."
        )
    else:
        st.caption(
            "SHAP attributions indicate how each feature shifted this model's predicted log-odds relative to "
            f"its baseline ({exp['base_value']:.3f}). These describe model behavior only and are not proof of causation."
        )

        inc_df = exp["increasing_df"]
        dec_df = exp["decreasing_df"]

        c_inc, c_dec = st.columns(2)
        with c_inc:
            st.markdown("**Factors Increasing Predicted Churn Risk**")
            if len(inc_df) == 0:
                st.caption("No features pushed predicted risk upward for this profile.")
            else:
                for _, row in inc_df.head(5).iterrows():
                    st.write(f"- {row['Feature_Context']}: `+{row['SHAP_Impact']:.4f}`")

        with c_dec:
            st.markdown("**Factors Decreasing Predicted Churn Risk**")
            if len(dec_df) == 0:
                st.caption("No features pushed predicted risk downward for this profile.")
            else:
                for _, row in dec_df.head(5).iterrows():
                    st.write(f"- {row['Feature_Context']}: `{row['SHAP_Impact']:.4f}`")

        plot_df = exp["explanation_df"].head(10).sort_values("SHAP_Impact", ascending=True)
        fig_shap = px.bar(
            plot_df,
            x="SHAP_Impact",
            y="Feature_Context",
            orientation="h",
            color="Direction",
            color_discrete_map={
                "Increases Risk": RISK_HIGH_COLOR,
                "Decreases Risk": ACCENT_BLUE,
                "Neutral": "#94A3B8",
            },
            text=plot_df["SHAP_Impact"].map(lambda v: f"{v:+.3f}"),
        )
        fig_shap.update_traces(
            textposition="outside",
            hovertemplate="%{y}<br>SHAP Contribution (log-odds): %{x:+.4f}<extra></extra>",
        )
        fig_shap.update_xaxes(title_text="SHAP Contribution (Log-Odds Impact)")
        fig_shap.update_yaxes(title_text="")
        apply_plotly_minimal_layout(fig_shap, title="Top Feature Contributions to This Prediction", height=400)
        st.plotly_chart(fig_shap, width="stretch")
