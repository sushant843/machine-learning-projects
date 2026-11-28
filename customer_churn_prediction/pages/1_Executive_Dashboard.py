"""Core Page 1: Executive Dashboard for historical customer churn analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import (
    age_group_churn_summary,
    churn_distribution_summary,
    compute_kpis,
    filter_customers,
    geography_churn_summary,
    segment_churn_summary,
)
from src.predictor import load_model_and_config
from src.utils import (
    ACCENT_BLUE,
    APP_TITLE,
    RISK_HIGH_COLOR,
    SLATE_NEUTRAL,
    apply_minimal_theme,
    apply_plotly_minimal_layout,
    load_demo_dataset,
    render_page_header,
    render_sidebar_model_info,
)

st.set_page_config(
    page_title=f"Executive Dashboard | {APP_TITLE}",
    layout="wide",
)
apply_minimal_theme()

try:
    _, config = load_model_and_config()
    df = load_demo_dataset()
except Exception as exc:
    st.error(f"Unable to initialize dashboard data or model configuration: {exc}")
    st.stop()

render_page_header(
    "Executive Dashboard",
    "Historical customer retention and churn overview based on the demonstration dataset (Churn_Modelling.csv).",
)

# Sidebar Filters
with st.sidebar:
    st.markdown("### Dashboard Filters")
    geo_options = sorted(df["Geography"].unique().tolist())
    selected_geos = st.multiselect("Geography", options=geo_options, default=geo_options)

    gender_options = sorted(df["Gender"].unique().tolist())
    selected_genders = st.multiselect("Gender", options=gender_options, default=gender_options)

    min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
    selected_age_range = st.slider(
        "Age Range",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age),
    )

    product_options = sorted(df["NumOfProducts"].unique().tolist())
    selected_products = st.multiselect(
        "Number of Products",
        options=product_options,
        default=product_options,
    )

    active_label_map = {"Active (1)": 1, "Inactive (0)": 0}
    selected_active_labels = st.multiselect(
        "Active Membership",
        options=list(active_label_map.keys()),
        default=list(active_label_map.keys()),
    )
    selected_active = [active_label_map[lbl] for lbl in selected_active_labels]

render_sidebar_model_info(config)

filtered_df = filter_customers(
    df,
    geographies=selected_geos,
    genders=selected_genders,
    age_range=selected_age_range,
    products=selected_products,
    active_statuses=selected_active,
)

kpis = compute_kpis(filtered_df)

# A. KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{kpis['total_customers']:,}")
k2.metric("Retained Customers", f"{kpis['retained_customers']:,}")
k3.metric("Churned Customers", f"{kpis['churned_customers']:,}")
k4.metric("Overall Churn Rate", f"{kpis['churn_rate']:.2f}%")

if kpis["total_customers"] == 0:
    st.warning(
        "No customers match the current filter criteria. Adjust one or more sidebar filters to view analytics."
    )
    st.stop()

st.caption(
    "Note: Metrics and charts reflect historical patterns observed in the demonstration dataset, "
    "not live banking feeds or causal relationships."
)

# B. Churn Distribution & C. Geographic Analysis
col_left, col_right = st.columns([1, 1.35])

with col_left:
    dist_df = churn_distribution_summary(filtered_df)
    fig_dist = px.bar(
        dist_df,
        x="Status",
        y="Customer_Count",
        color="Status",
        color_discrete_map={"Retained (0)": ACCENT_BLUE, "Churned (1)": RISK_HIGH_COLOR},
        text=dist_df.apply(lambda r: f"{r['Customer_Count']:,} ({r['Percentage']:.1f}%)", axis=1),
        custom_data=["Percentage"],
    )
    fig_dist.update_traces(
        textposition="outside",
        hovertemplate="%{x}<br>Customers: %{y:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>",
        showlegend=False,
    )
    fig_dist.update_yaxes(title_text="Customer Count", range=[0, dist_df["Customer_Count"].max() * 1.18])
    fig_dist.update_xaxes(title_text="")
    apply_plotly_minimal_layout(fig_dist, title="Overall Churn Distribution")
    st.plotly_chart(fig_dist, width="stretch")

with col_right:
    geo_df = geography_churn_summary(filtered_df)
    fig_geo = go.Figure()
    fig_geo.add_trace(
        go.Bar(
            name="Total Customers",
            x=geo_df["Label"],
            y=geo_df["Customer_Count"],
            marker_color=SLATE_NEUTRAL,
            text=geo_df["Customer_Count"].map(lambda v: f"{v:,}"),
            textposition="outside",
            hovertemplate="Country: %{x}<br>Total Customers: %{y:,}<extra></extra>",
        )
    )
    fig_geo.add_trace(
        go.Bar(
            name="Churned Customers",
            x=geo_df["Label"],
            y=geo_df["Churned_Count"],
            marker_color=RISK_HIGH_COLOR,
            text=geo_df.apply(lambda r: f"{r['Churned_Count']:,} ({r['Churn_Rate']:.1f}%)", axis=1),
            textposition="outside",
            customdata=geo_df["Churn_Rate"],
            hovertemplate=(
                "Country: %{x}<br>Churned Customers: %{y:,}"
                "<br>Churn Rate: %{customdata:.2f}%<extra></extra>"
            ),
        )
    )
    fig_geo.update_layout(barmode="group")
    fig_geo.update_yaxes(title_text="Customer Count", range=[0, geo_df["Customer_Count"].max() * 1.20])
    fig_geo.update_xaxes(title_text="Geography")
    apply_plotly_minimal_layout(fig_geo, title="Customer Volume & Churn by Geography")
    st.plotly_chart(fig_geo, width="stretch")

with st.expander("Geographic Breakdown Table"):
    geo_display = geo_df[["Label", "Customer_Count", "Churned_Count", "Churn_Rate"]].rename(
        columns={
            "Label": "Country",
            "Customer_Count": "Total Customers",
            "Churned_Count": "Churned Customers",
            "Churn_Rate": "Churn Rate (%)",
        }
    )
    st.dataframe(geo_display, width="stretch", hide_index=True)

# D. Age Analysis
st.markdown("### Age-Based Churn Analysis")
age_df = age_group_churn_summary(filtered_df)

age_col1, age_col2 = st.columns(2)
with age_col1:
    fig_age_vol = px.bar(
        age_df,
        x="Age_Group",
        y="Customer_Count",
        text=age_df["Customer_Count"].map(lambda v: f"{v:,}"),
        color_discrete_sequence=[ACCENT_BLUE],
    )
    fig_age_vol.update_traces(
        textposition="outside",
        hovertemplate="Age Group: %{x}<br>Customers: %{y:,}<extra></extra>",
    )
    fig_age_vol.update_yaxes(title_text="Customer Count", range=[0, max(age_df["Customer_Count"].max(), 1) * 1.18])
    fig_age_vol.update_xaxes(title_text="Age Group")
    apply_plotly_minimal_layout(fig_age_vol, title="Customer Distribution by Age Group", height=350)
    st.plotly_chart(fig_age_vol, width="stretch")

with age_col2:
    fig_age_rate = px.bar(
        age_df,
        x="Age_Group",
        y="Churn_Rate",
        text=age_df["Churn_Rate"].map(lambda v: f"{v:.1f}%"),
        custom_data=["Customer_Count", "Churned_Count"],
        color_discrete_sequence=[RISK_HIGH_COLOR],
    )
    fig_age_rate.update_traces(
        textposition="outside",
        hovertemplate=(
            "Age Group: %{x}<br>Churn Rate: %{y:.2f}%"
            "<br>Churned: %{customdata[1]:,} / %{customdata[0]:,}<extra></extra>"
        ),
    )
    fig_age_rate.update_yaxes(title_text="Churn Rate (%)", range=[0, min(115, max(age_df["Churn_Rate"].max(), 1) * 1.22)])
    fig_age_rate.update_xaxes(title_text="Age Group")
    apply_plotly_minimal_layout(fig_age_rate, title="Churn Rate (%) by Age Group", height=350)
    st.plotly_chart(fig_age_rate, width="stretch")

# E. Product and Activity Analysis
st.markdown("### Product Holdings & Engagement Analysis")
p_col1, p_col2, p_col3 = st.columns(3)

product_df = segment_churn_summary(filtered_df, "NumOfProducts")
product_df["Label"] = product_df["Label"].map(lambda v: f"{v} Product(s)")
active_df = segment_churn_summary(filtered_df, "IsActiveMember", {0: "Inactive (0)", 1: "Active (1)"})
card_df = segment_churn_summary(filtered_df, "HasCrCard", {0: "No Card (0)", 1: "Has Card (1)"})

for container, seg_df, chart_title, x_label in [
    (p_col1, product_df, "Churn Rate by Number of Products", "Products Held"),
    (p_col2, active_df, "Churn Rate by Active Membership", "Membership Status"),
    (p_col3, card_df, "Churn Rate by Credit Card Ownership", "Credit Card Status"),
]:
    with container:
        fig_seg = px.bar(
            seg_df,
            x="Label",
            y="Churn_Rate",
            text=seg_df.apply(lambda r: f"{r['Churn_Rate']:.1f}%<br>(n={r['Customer_Count']:,})", axis=1),
            custom_data=["Customer_Count", "Churned_Count"],
            color_discrete_sequence=[ACCENT_BLUE],
        )
        fig_seg.update_traces(
            textposition="outside",
            hovertemplate=(
                "%{x}<br>Churn Rate: %{y:.2f}%"
                "<br>Churned: %{customdata[1]:,} / %{customdata[0]:,}<extra></extra>"
            ),
        )
        fig_seg.update_yaxes(title_text="Churn Rate (%)", range=[0, min(122, max(seg_df["Churn_Rate"].max(), 1) * 1.28)])
        fig_seg.update_xaxes(title_text=x_label)
        apply_plotly_minimal_layout(fig_seg, title=chart_title, height=350)
        st.plotly_chart(fig_seg, width="stretch")
