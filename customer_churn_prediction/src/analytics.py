"""Descriptive analytics and churn aggregations for the Executive Dashboard."""

from __future__ import annotations

import pandas as pd

AGE_BINS = [17, 29, 39, 49, 59, 120]
AGE_LABELS = ["18–29", "30–39", "40–49", "50–59", "60+"]


def filter_customers(
    df: pd.DataFrame,
    geographies: list[str] | None = None,
    genders: list[str] | None = None,
    age_range: tuple[int, int] | None = None,
    products: list[int] | None = None,
    active_statuses: list[int] | None = None,
) -> pd.DataFrame:
    """Apply interactive dashboard filters without mutating the source dataset."""
    mask = pd.Series(True, index=df.index)

    if geographies is not None:
        mask &= df["Geography"].isin(geographies)
    if genders is not None:
        mask &= df["Gender"].isin(genders)
    if age_range is not None:
        min_age, max_age = age_range
        mask &= (df["Age"] >= min_age) & (df["Age"] <= max_age)
    if products is not None:
        mask &= df["NumOfProducts"].isin(products)
    if active_statuses is not None:
        mask &= df["IsActiveMember"].isin(active_statuses)

    return df.loc[mask]


def compute_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute core customer retention and churn KPIs."""
    total = int(len(df))
    if total == 0:
        return {
            "total_customers": 0,
            "retained_customers": 0,
            "churned_customers": 0,
            "churn_rate": 0.0,
        }

    churned = int(df["Exited"].sum())
    retained = total - churned
    churn_rate = (churned / total) * 100.0
    return {
        "total_customers": total,
        "retained_customers": retained,
        "churned_customers": churned,
        "churn_rate": churn_rate,
    }


def churn_distribution_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize retained vs. churned counts and percentages."""
    total = len(df)
    if total == 0:
        return pd.DataFrame(columns=["Status", "Exited", "Customer_Count", "Percentage"])

    counts = df["Exited"].value_counts().reindex([0, 1], fill_value=0)
    return pd.DataFrame({
        "Status": ["Retained (0)", "Churned (1)"],
        "Exited": [0, 1],
        "Customer_Count": [int(counts[0]), int(counts[1])],
        "Percentage": [round(counts[0] / total * 100, 2), round(counts[1] / total * 100, 2)],
    })


def segment_churn_summary(
    df: pd.DataFrame,
    group_col: str,
    label_map: dict | None = None,
) -> pd.DataFrame:
    """Compute customer count, churn count, and churn rate (%) for a grouping column."""
    if len(df) == 0:
        return pd.DataFrame(columns=[group_col, "Label", "Customer_Count", "Churned_Count", "Churn_Rate"])

    grouped = (
        df.groupby(group_col, observed=False)["Exited"]
        .agg(Customer_Count="count", Churned_Count="sum", Churn_Rate="mean")
        .reset_index()
    )
    grouped["Customer_Count"] = grouped["Customer_Count"].astype(int)
    grouped["Churned_Count"] = grouped["Churned_Count"].astype(int)
    grouped["Churn_Rate"] = (grouped["Churn_Rate"] * 100.0).round(2)

    if label_map is not None:
        grouped["Label"] = grouped[group_col].map(label_map).fillna(grouped[group_col].astype(str))
    else:
        grouped["Label"] = grouped[group_col].astype(str)

    return grouped


def geography_churn_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute country-level customer volume, churn count, and churn rate (%)."""
    summary = segment_churn_summary(df, "Geography")
    return summary.sort_values("Churn_Rate", ascending=False).reset_index(drop=True)


def age_group_churn_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket customers into clean age bands and compute volume and churn rate (%)."""
    if len(df) == 0:
        return pd.DataFrame(columns=["Age_Group", "Customer_Count", "Churned_Count", "Churn_Rate"])

    age_groups = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=True)
    temp = pd.DataFrame({"Age_Group": age_groups, "Exited": df["Exited"]})
    grouped = (
        temp.groupby("Age_Group", observed=False)["Exited"]
        .agg(Customer_Count="count", Churned_Count="sum", Churn_Rate="mean")
        .reset_index()
    )
    grouped["Customer_Count"] = grouped["Customer_Count"].fillna(0).astype(int)
    grouped["Churned_Count"] = grouped["Churned_Count"].fillna(0).astype(int)
    grouped["Churn_Rate"] = (grouped["Churn_Rate"].fillna(0.0) * 100.0).round(2)
    return grouped
