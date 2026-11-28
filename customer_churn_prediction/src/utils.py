"""Shared paths, formatting helpers, dataset loading, and minimal UI utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"
DATA_PATH = PROJECT_ROOT / "data" / "Churn_Modelling.csv"

APP_TITLE = "Bank Customer Churn Intelligence Platform"
APP_SUBTITLE = "Understand customer behavior. Predict churn risk. Make informed decisions."

ACCENT_BLUE = "#1E40AF"
SLATE_NEUTRAL = "#64748B"
RISK_HIGH_COLOR = "#B91C1C"
RISK_LOW_COLOR = "#1E40AF"
BORDER_COLOR = "#E2E8F0"


@st.cache_data(show_spinner=False)
def load_demo_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the demonstration bank churn dataset once per cache lifecycle."""
    if not path.exists():
        raise FileNotFoundError(
            f"Demonstration dataset not found at '{path}'. Ensure 'data/Churn_Modelling.csv' exists."
        )
    return pd.read_csv(path)


def apply_minimal_theme() -> None:
    """Apply a clean, restrained banking analytics aesthetic."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #FFFFFF;
                color: #0F172A;
            }
            [data-testid="stSidebar"] {
                background-color: #F8FAFC;
                border-right: 1px solid #E2E8F0;
            }
            [data-testid="stMetric"] {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                padding: 0.85rem 1rem;
            }
            [data-testid="stMetricLabel"] {
                color: #475569;
                font-size: 0.85rem;
                font-weight: 500;
            }
            [data-testid="stMetricValue"] {
                color: #0F172A;
                font-weight: 600;
            }
            .platform-header {
                padding-bottom: 0.75rem;
                margin-bottom: 1.25rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .platform-title {
                font-size: 1.75rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0;
                line-height: 1.25;
            }
            .platform-subtitle {
                font-size: 0.95rem;
                color: #475569;
                margin-top: 0.25rem;
                margin-bottom: 0;
            }
            .risk-card {
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                padding: 1.25rem 1.5rem;
                background-color: #F8FAFC;
            }
            .risk-badge-high {
                display: inline-block;
                padding: 0.25rem 0.75rem;
                border-radius: 4px;
                background-color: #FEE2E2;
                color: #991B1B;
                font-weight: 600;
                font-size: 0.9rem;
                border: 1px solid #FCA5A5;
            }
            .risk-badge-low {
                display: inline-block;
                padding: 0.25rem 0.75rem;
                border-radius: 4px;
                background-color: #DBEAFE;
                color: #1E40AF;
                font-weight: 600;
                font-size: 0.9rem;
                border: 1px solid #93C5FD;
            }
            .small-caption {
                font-size: 0.82rem;
                color: #64748B;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(section_title: str, description: str | None = None) -> None:
    """Render consistent minimal page header."""
    desc_html = f'<p class="platform-subtitle">{description}</p>' if description else ""
    st.markdown(
        f"""
        <div class="platform-header">
            <p class="platform-title">{section_title}</p>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_model_info(config: dict[str, Any]) -> None:
    """Display documented model metadata and threshold in the sidebar."""
    threshold = float(config["selected_threshold"])
    test_metrics = config.get("test_metrics_selected_threshold", {})

    with st.sidebar:
        st.markdown("---")
        st.markdown("**Model Reference**")
        st.caption(
            f"Model: {config.get('winning_model', 'XGBoost')}\n\n"
            f"Threshold: {threshold * 100:.0f}% (`{threshold:.2f}`)\n\n"
            f"Test ROC-AUC: `{test_metrics.get('ROC-AUC', 0):.4f}`\n\n"
            f"Test PR-AUC: `{test_metrics.get('PR-AUC', 0):.4f}`\n\n"
            f"Test F1 (t={threshold:.2f}): `{test_metrics.get('F1-Score', 0):.4f}`"
        )
        st.caption(
            "Demonstration platform using historical data (`Churn_Modelling.csv`). "
            "Not connected to live banking systems."
        )


def apply_plotly_minimal_layout(fig, title: str | None = None, height: int = 380):
    """Apply consistent minimal styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A")) if title else None,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        height=height,
        margin=dict(l=40, r=24, t=48 if title else 24, b=40),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1"),
        yaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    return fig
