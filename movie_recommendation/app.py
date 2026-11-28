"""Simple Streamlit interface for the Netflix Movie & TV Show Recommendation System."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src import NetflixRecommender  # noqa: E402

DATASET_PATH = APP_DIR / "data" / "netflix_titles.csv"


@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_recommender() -> NetflixRecommender:
    """Load the dataset and fit TF-IDF vectorizers once per app session."""
    return NetflixRecommender.from_csv(DATASET_PATH)


def _format_available(value: Any) -> str | None:
    """Return a clean string when metadata is present, otherwise None."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _parse_match_percentage(match_score: Any) -> float:
    """Parse a formatted Match_Score string (e.g. '40.0%') into a float."""
    try:
        return float(str(match_score).strip().rstrip("%"))
    except ValueError:
        return 0.0


def _unique_duplicate_options(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate catalog entries that share identical type and release year."""
    seen: set[tuple[str, int | None]] = set()
    unique: list[dict[str, Any]] = []
    for candidate in candidates:
        key = (str(candidate.get("type", "")), candidate.get("release_year"))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def render_title_details(record: pd.Series) -> None:
    """Display available metadata for the selected movie or TV show."""
    st.subheader(record["title"])

    quick_facts = []
    if content_type := _format_available(record.get("type")):
        quick_facts.append(f"**Type:** {content_type}")
    if release_year := _format_available(record.get("release_year")):
        quick_facts.append(f"**Release Year:** {release_year}")
    if rating := _format_available(record.get("rating")):
        quick_facts.append(f"**Rating:** {rating}")
    if duration := _format_available(record.get("duration")):
        quick_facts.append(f"**Duration:** {duration}")

    if quick_facts:
        st.markdown(" | ".join(quick_facts))

    detail_fields = [
        ("Genre", record.get("listed_in")),
        ("Director", record.get("director")),
        ("Cast", record.get("cast")),
        ("Country", record.get("country")),
        ("Description", record.get("description")),
    ]
    for label, raw_value in detail_fields:
        clean_value = _format_available(raw_value)
        if clean_value:
            st.markdown(f"**{label}:** {clean_value}")


def render_recommendations(recommendations: pd.DataFrame) -> None:
    """Render top-5 recommended titles with Match_Score progress indicators."""
    st.subheader("Top 5 Similar Recommendations")

    if recommendations.empty:
        st.info("No similar recommendations could be found for this title.")
        return

    # Keep recommendations sorted descending by Match_Score percentage.
    sorted_recs = recommendations.copy()
    sorted_recs["_score_num"] = sorted_recs["Match_Score"].apply(_parse_match_percentage)
    sorted_recs = sorted_recs.sort_values(by="_score_num", ascending=False, kind="mergesort")

    for rank, (_, row) in enumerate(sorted_recs.iterrows(), start=1):
        score_pct = float(row["_score_num"])
        score_ratio = max(0.0, min(1.0, score_pct / 100.0))

        with st.container(border=True):
            col_info, col_score = st.columns([3, 1])

            with col_info:
                st.markdown(f"#### {rank}. {row['title']}")
                meta_parts = []
                if rec_type := _format_available(row.get("type")):
                    meta_parts.append(rec_type)
                if rec_year := _format_available(row.get("release_year")):
                    meta_parts.append(rec_year)
                if rec_genres := _format_available(row.get("listed_in")):
                    meta_parts.append(rec_genres)
                if meta_parts:
                    st.caption(" • ".join(meta_parts))

                if rec_desc := _format_available(row.get("description")):
                    st.write(rec_desc)

            with col_score:
                st.markdown(f"**Metadata Match Score**")
                st.markdown(f"### {row['Match_Score']}")
                st.progress(score_ratio)

    st.caption(
        "Note: The Metadata Match Score shows weighted cosine similarity across plot description (35%), "
        "genres (30%), cast (20%), director (10%), and content type (5%). "
        "It is a metadata similarity score—not a probability or guarantee that you will like or watch a title."
    )


def main() -> None:
    st.set_page_config(
        page_title="Movie Recommendation System",
        layout="centered",
    )

    st.title("Movie Recommendation System")
    st.caption("Search a Netflix movie or TV show to view its details and top 5 similar titles.")

    recommender = load_recommender()

    with st.form("search_form"):
        title_input = st.text_input(
            "Movie or TV Show Title",
            placeholder="e.g., Inception, Layla Majnun, Death Note",
        )
        search_clicked = st.form_submit_button("Search", type="primary")

    if search_clicked:
        st.session_state["searched_title"] = title_input
        st.session_state["search_submitted"] = True
        st.session_state.pop("duplicate_choice", None)

    if not st.session_state.get("search_submitted", False):
        return

    query = st.session_state.get("searched_title", "")
    resolution = recommender.resolve_title(query)

    if resolution.status == "invalid_input":
        st.warning("Please enter a movie or TV show title to search.")
        return

    if resolution.status == "not_found":
        st.warning("Sorry, this title is not available in our dataset.")
        return

    selected_type: str | None = None
    selected_year: int | None = None

    # Handle titles that appear as multiple distinct Movie / TV Show entries (e.g. Death Note).
    if resolution.duplicate_candidates:
        unique_options = _unique_duplicate_options(resolution.duplicate_candidates)
        if len(unique_options) > 1:
            option_labels = [
                f"{item['title']} — {item['type']} ({item['release_year']})"
                for item in unique_options
            ]
            st.info(
                f"Multiple entries match '{query.strip()}'. "
                "Please select the content type and release year:"
            )
            chosen_label = st.selectbox(
                "Choose matching title",
                options=option_labels,
                index=None,
                placeholder="Select Movie or TV Show and release year...",
                key="duplicate_choice",
            )
            if chosen_label is None:
                return

            chosen_item = unique_options[option_labels.index(chosen_label)]
            selected_type = str(chosen_item["type"])
            selected_year = chosen_item["release_year"]
            resolution = recommender.resolve_title(
                query,
                content_type=selected_type,
                release_year=selected_year,
            )

    if resolution.status != "ok" or resolution.query_idx is None:
        st.warning("Sorry, this title is not available in our dataset.")
        return

    selected_record = recommender.df.iloc[resolution.query_idx]
    st.divider()
    render_title_details(selected_record)

    st.divider()
    if selected_type is not None or selected_year is not None:
        recommendations = recommender.recommend_movie(
            query,
            top_n=5,
            content_type=selected_type,
            release_year=selected_year,
        )
    else:
        recommendations = recommender.recommend_movie(query, top_n=5)

    render_recommendations(recommendations)


if __name__ == "__main__":
    main()
