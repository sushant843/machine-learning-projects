"""Weighted multi-field content-based Netflix recommender with filtering and explanations."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel

from .feature_engineering import METADATA_FIELDS, FeatureMatrices, build_feature_matrices
from .preprocessing import load_dataset, normalize_entity_token, preprocess_titles

DEFAULT_WEIGHTS: dict[str, float] = {
    "genre": 0.30,
    "description": 0.35,
    "cast": 0.20,
    "director": 0.10,
    "type": 0.05,
}

OUTPUT_COLUMNS: list[str] = [
    "title",
    "type",
    "release_year",
    "listed_in",
    "description",
    "director",
    "Match_Score",
    "Explanation",
]

_FILTER_ALIASES: dict[str, str] = {
    "type": "type",
    "content_type": "type",
    "genre": "genre",
    "genres": "genre",
    "min_year": "min_year",
    "min_release_year": "min_year",
    "max_year": "max_year",
    "max_release_year": "max_year",
    "rating": "rating",
    "ratings": "rating",
}

_DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "netflix_titles.csv"


@dataclass(frozen=True)
class TitleResolution:
    """Result of resolving a user-supplied title against the catalog."""

    status: str  # "ok", "invalid_input", "not_found", "disambiguation_not_found"
    query_idx: int | None
    message: str
    suggestions: list[str]
    duplicate_candidates: list[dict[str, Any]]
    ambiguous: bool = False


def normalize_weights(weights: Mapping[str, float] | None = None) -> dict[str, float]:
    """Validate and normalize per-field similarity weights so they sum to 1.0.

    Missing fields when providing custom overrides default to ``0.0``, making
    it easy to test single-field or subset weighting experiments.
    """
    if weights is None:
        raw = dict(DEFAULT_WEIGHTS)
    else:
        unknown = set(weights.keys()) - set(METADATA_FIELDS)
        if unknown:
            raise ValueError(
                f"Unknown weight fields {sorted(unknown)}. "
                f"Valid fields are {list(METADATA_FIELDS)}."
            )
        raw = {field: float(weights.get(field, 0.0)) for field in METADATA_FIELDS}

    for field, val in raw.items():
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Weight for '{field}' must be a non-negative finite number, got {val}.")

    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("At least one metadata field weight must be strictly positive.")

    return {field: val / total for field, val in raw.items()}


def _is_inactive_filter_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        stripped = value.strip()
        return stripped == "" or stripped.lower() == "all"
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0
    return False


def _to_lower_list(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        items = [value]
    else:
        items = list(value)
    return [str(v).strip().lower() for v in items if str(v).strip() and str(v).strip().lower() != "all"]


def _overlap_preserving_order(
    query_items: list[str],
    candidate_items: list[str],
) -> list[str]:
    """Return items from ``query_items`` that also appear in ``candidate_items``."""
    candidate_tokens = {normalize_entity_token(item) for item in candidate_items}
    candidate_tokens.discard("")
    matched: list[str] = []
    seen: set[str] = set()
    for item in query_items:
        tok = normalize_entity_token(item)
        if tok and tok in candidate_tokens and tok not in seen:
            matched.append(item)
            seen.add(tok)
    return matched


class NetflixRecommender:
    """Content-based recommender computing weighted multi-field cosine similarity on demand."""

    def __init__(
        self,
        df: pd.DataFrame,
        weights: Mapping[str, float] | None = None,
        description_min_df: int = 2,
        description_max_df: float = 0.85,
    ) -> None:
        self.df: pd.DataFrame = preprocess_titles(df)
        self.weights: dict[str, float] = normalize_weights(weights)
        self.features: FeatureMatrices = build_feature_matrices(
            self.df,
            description_min_df=description_min_df,
            description_max_df=description_max_df,
        )

        # Map normalized lowercase titles -> list of integer DataFrame row positions.
        self._title_index: dict[str, list[int]] = {}
        for idx, norm_title in enumerate(self.df["title_normalized"]):
            self._title_index.setdefault(norm_title, []).append(idx)

        self._unique_normalized_titles: list[str] = list(self._title_index.keys())
        self._desc_feature_names: np.ndarray | None = None
        desc_mat = self.features.matrices["description"]
        if desc_mat.shape[1] > 0:
            self._desc_feature_names = self.features.vectorizers["description"].get_feature_names_out()

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path = _DEFAULT_DATASET_PATH,
        weights: Mapping[str, float] | None = None,
        description_min_df: int = 2,
        description_max_df: float = 0.85,
    ) -> NetflixRecommender:
        """Load dataset from CSV and initialize a fitted recommender."""
        raw_df = load_dataset(csv_path)
        return cls(
            raw_df,
            weights=weights,
            description_min_df=description_min_df,
            description_max_df=description_max_df,
        )

    def get_filter_options(self) -> dict[str, Any]:
        """Return catalog filter choices for downstream UIs (e.g. Streamlit)."""
        genres = sorted(
            {genre for genre_list in self.df["genre_list"] for genre in genre_list if genre}
        )
        types = sorted({t for t in self.df["type"] if t})
        # Exclude duration-shifted strings like "74 min" from rating filter choices if needed,
        # while keeping all real ratings intact.
        ratings = sorted(
            {r for r in self.df["rating"] if r and not r.lower().endswith(" min")}
        )
        valid_years = self.df["release_year"].dropna()
        min_year = int(valid_years.min()) if len(valid_years) > 0 else 1900
        max_year = int(valid_years.max()) if len(valid_years) > 0 else 2025
        return {
            "types": types,
            "genres": genres,
            "ratings": ratings,
            "min_year": min_year,
            "max_year": max_year,
        }

    def suggest_titles(self, query: str, limit: int = 5) -> list[str]:
        """Suggest partial or fuzzy title matches without treating input as regex."""
        cleaned_query = query.strip().lower()
        if not cleaned_query:
            return []

        mask = self.df["title_normalized"].str.contains(
            cleaned_query, regex=False, na=False
        )
        substring_matches = list(dict.fromkeys(self.df.loc[mask, "title"].tolist()))
        if len(substring_matches) >= limit:
            return substring_matches[:limit]

        # Supplement with fuzzy sequence matches for typos like "Incepton".
        close_norm = difflib.get_close_matches(
            cleaned_query,
            self._unique_normalized_titles,
            n=limit,
            cutoff=0.6,
        )
        suggestions = list(substring_matches)
        for norm_key in close_norm:
            candidate_title = str(self.df.loc[self._title_index[norm_key][0], "title"])
            if candidate_title not in suggestions:
                suggestions.append(candidate_title)
            if len(suggestions) >= limit:
                break
        return suggestions[:limit]

    def _row_summary(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        year_val = row["release_year"]
        return {
            "index": idx,
            "title": str(row["title"]),
            "type": str(row["type"]),
            "release_year": int(year_val) if pd.notna(year_val) else None,
            "listed_in": str(row["listed_in"]),
            "rating": str(row["rating"]),
        }

    def resolve_title(
        self,
        title: object,
        content_type: str | None = None,
        release_year: int | None = None,
    ) -> TitleResolution:
        """Resolve a query title, supporting disambiguation and fallback suggestions."""
        if not isinstance(title, str) or not title.strip():
            return TitleResolution(
                status="invalid_input",
                query_idx=None,
                message="Please provide a non-empty movie or TV show title.",
                suggestions=[],
                duplicate_candidates=[],
            )

        raw_stripped = title.strip()
        query_norm = raw_stripped.lower()

        if query_norm not in self._title_index:
            suggestions = self.suggest_titles(raw_stripped, limit=5)
            if suggestions:
                msg = (
                    f"'{raw_stripped}' was not found. "
                    f"Did you mean: {', '.join(suggestions[:3])}?"
                )
            else:
                msg = f"Could not find '{raw_stripped}' or any close matches in the catalog."
            return TitleResolution(
                status="not_found",
                query_idx=None,
                message=msg,
                suggestions=suggestions,
                duplicate_candidates=[],
            )

        matching_indices = self._title_index[query_norm]
        if len(matching_indices) == 1:
            idx = matching_indices[0]
            if content_type is not None and content_type.strip():
                row_type = str(self.df.at[idx, "type"]).strip().lower()
                if row_type != content_type.strip().lower():
                    return TitleResolution(
                        status="disambiguation_not_found",
                        query_idx=None,
                        message=(
                            f"Found '{self.df.at[idx, 'title']}' ({self.df.at[idx, 'type']}), "
                            f"which does not match content_type='{content_type}'."
                        ),
                        suggestions=[],
                        duplicate_candidates=[self._row_summary(idx)],
                    )
            if release_year is not None:
                row_year = self.df.at[idx, "release_year"]
                if pd.isna(row_year) or int(row_year) != int(release_year):
                    return TitleResolution(
                        status="disambiguation_not_found",
                        query_idx=None,
                        message=(
                            f"Found '{self.df.at[idx, 'title']}' ({row_year}), "
                            f"which does not match release_year={release_year}."
                        ),
                        suggestions=[],
                        duplicate_candidates=[self._row_summary(idx)],
                    )
            return TitleResolution(
                status="ok",
                query_idx=idx,
                message="Matched exact title.",
                suggestions=[],
                duplicate_candidates=[],
                ambiguous=False,
            )

        # Multiple rows share the same lowercase title (e.g. Death Note Movie vs TV Show).
        duplicate_candidates = [self._row_summary(i) for i in matching_indices]
        filtered_indices = list(matching_indices)

        if content_type is not None and content_type.strip():
            target_type = content_type.strip().lower()
            filtered_indices = [
                i
                for i in filtered_indices
                if str(self.df.at[i, "type"]).strip().lower() == target_type
            ]

        if release_year is not None:
            target_year = int(release_year)
            filtered_indices = [
                i
                for i in filtered_indices
                if pd.notna(self.df.at[i, "release_year"])
                and int(self.df.at[i, "release_year"]) == target_year
            ]

        if not filtered_indices:
            return TitleResolution(
                status="disambiguation_not_found",
                query_idx=None,
                message=(
                    f"Multiple titles matched '{raw_stripped}', but none matched "
                    f"type={content_type!r} and release_year={release_year!r}."
                ),
                suggestions=[],
                duplicate_candidates=duplicate_candidates,
                ambiguous=True,
            )

        # Prefer exact case-sensitive match if still multiple, else first match.
        exact_case = [
            i for i in filtered_indices if str(self.df.at[i, "title"]) == raw_stripped
        ]
        chosen_idx = exact_case[0] if exact_case else filtered_indices[0]
        still_ambiguous = len(filtered_indices) > 1 and (
            content_type is None and release_year is None
        )
        chosen_summary = self._row_summary(chosen_idx)
        msg = (
            f"Multiple catalog entries matched '{raw_stripped}'. "
            f"Selected '{chosen_summary['title']}' ({chosen_summary['type']}, "
            f"{chosen_summary['release_year']}). Pass content_type or release_year to disambiguate."
            if still_ambiguous
            else "Matched title with disambiguation."
        )
        return TitleResolution(
            status="ok",
            query_idx=chosen_idx,
            message=msg,
            suggestions=[],
            duplicate_candidates=duplicate_candidates,
            ambiguous=still_ambiguous,
        )

    def _build_filter_mask(
        self,
        query_idx: int,
        filters: Mapping[str, Any] | None,
    ) -> np.ndarray:
        """Build a boolean candidate mask BEFORE top-N truncation.

        Also excludes the queried item itself and any duplicate catalog entry
        with the exact same normalized title, content type, and release year.
        """
        mask = np.ones(len(self.df), dtype=bool)
        mask[query_idx] = False

        q_norm = self.df.at[query_idx, "title_normalized"]
        q_type = self.df.at[query_idx, "type_normalized"]
        q_year = self.df.at[query_idx, "release_year"]
        same_title_indices = self._title_index.get(q_norm, [])
        for dup_idx in same_title_indices:
            if dup_idx == query_idx:
                continue
            dup_type = self.df.at[dup_idx, "type_normalized"]
            dup_year = self.df.at[dup_idx, "release_year"]
            years_equal = (pd.isna(q_year) and pd.isna(dup_year)) or (
                pd.notna(q_year) and pd.notna(dup_year) and int(q_year) == int(dup_year)
            )
            if dup_type == q_type and years_equal:
                mask[dup_idx] = False

        if not filters:
            return mask

        normalized_filters: dict[str, Any] = {}
        for raw_key, value in filters.items():
            canonical_key = _FILTER_ALIASES.get(raw_key)
            if canonical_key is None:
                raise ValueError(
                    f"Unknown filter key '{raw_key}'. "
                    "Supported keys: type, genre, min_year, max_year, rating."
                )
            if not _is_inactive_filter_value(value):
                normalized_filters[canonical_key] = value

        if "type" in normalized_filters:
            allowed_types = _to_lower_list(normalized_filters["type"])
            if allowed_types:
                type_series = self.df["type"].str.strip().str.lower()
                mask &= type_series.isin(allowed_types).to_numpy()

        if "genre" in normalized_filters:
            target_genres = _to_lower_list(normalized_filters["genre"])
            if target_genres:
                genre_match = self.df["genre_list"].apply(
                    lambda row_genres: any(
                        tg in rg.lower() for tg in target_genres for rg in row_genres
                    )
                )
                mask &= genre_match.to_numpy()

        if "min_year" in normalized_filters:
            min_year = int(normalized_filters["min_year"])
            years = self.df["release_year"]
            mask &= (years.notna() & (years >= min_year)).to_numpy()

        if "max_year" in normalized_filters:
            max_year = int(normalized_filters["max_year"])
            years = self.df["release_year"]
            mask &= (years.notna() & (years <= max_year)).to_numpy()

        if "rating" in normalized_filters:
            allowed_ratings = _to_lower_list(normalized_filters["rating"])
            if allowed_ratings:
                rating_series = self.df["rating"].str.strip().str.lower()
                mask &= rating_series.isin(allowed_ratings).to_numpy()

        return mask

    def _compute_field_similarities(
        self,
        query_idx: int,
        active_weights: Mapping[str, float],
    ) -> dict[str, np.ndarray]:
        """Compute cosine similarity vectors against one queried row on demand.

        Avoids materializing an O(N^2) dense similarity matrix by taking only
        the single-row dot product ``linear_kernel(mat[idx:idx+1], mat)`` for
        each weighted sparse matrix.
        """
        num_rows = len(self.df)
        per_field: dict[str, np.ndarray] = {}
        for field in METADATA_FIELDS:
            mat = self.features.matrices[field]
            if active_weights[field] == 0.0 or mat.shape[1] == 0 or mat[query_idx].nnz == 0:
                per_field[field] = np.zeros(num_rows, dtype=np.float64)
            else:
                per_field[field] = linear_kernel(
                    mat[query_idx : query_idx + 1], mat
                ).ravel()
        return per_field

    def _top_shared_plot_terms(
        self,
        query_idx: int,
        rec_idx: int,
        limit: int = 3,
    ) -> list[str]:
        """Extract the highest-scoring shared description terms via TF-IDF product."""
        if self._desc_feature_names is None:
            return []
        desc_mat = self.features.matrices["description"]
        q_row = desc_mat[query_idx]
        r_row = desc_mat[rec_idx]
        # Elementwise sparse product isolates terms present in both plot summaries.
        shared = q_row.multiply(r_row)
        if shared.nnz == 0:
            return []

        order = np.argsort(-shared.data)
        candidates = [str(self._desc_feature_names[shared.indices[pos]]) for pos in order]

        # Skip unigrams that are already covered by a higher-ranked bigram.
        selected: list[str] = []
        for term in candidates:
            if any(term in kept and term != kept for kept in selected):
                continue
            selected.append(term)
            if len(selected) >= limit:
                break
        return selected

    def explain_pair(
        self,
        query_idx: int,
        rec_idx: int,
        per_field_sims: Mapping[str, np.ndarray],
        weights: Mapping[str, float],
    ) -> dict[str, Any]:
        """Build deterministic metadata & contribution explanation for one pair."""
        raw_sims = {field: float(per_field_sims[field][rec_idx]) for field in METADATA_FIELDS}
        weighted_contribs = {
            field: float(weights[field] * raw_sims[field]) for field in METADATA_FIELDS
        }
        total_score = sum(weighted_contribs.values())

        matched_genres = _overlap_preserving_order(
            self.df.at[query_idx, "genre_list"],
            self.df.at[rec_idx, "genre_list"],
        )
        matched_cast = _overlap_preserving_order(
            self.df.at[query_idx, "cast_list"],
            self.df.at[rec_idx, "cast_list"],
        )
        matched_directors = _overlap_preserving_order(
            self.df.at[query_idx, "director_list"],
            self.df.at[rec_idx, "director_list"],
        )
        matched_plot_terms = self._top_shared_plot_terms(query_idx, rec_idx, limit=3)
        same_type = (
            self.df.at[query_idx, "type_normalized"]
            == self.df.at[rec_idx, "type_normalized"]
        )

        reasons: list[str] = []
        if matched_directors:
            reasons.append(f"Same director ({', '.join(matched_directors[:2])})")
        if matched_genres:
            reasons.append(f"Shares genres ({', '.join(matched_genres[:3])})")
        if matched_cast:
            preview_cast = ", ".join(matched_cast[:3])
            suffix = f" (+{len(matched_cast) - 3} more)" if len(matched_cast) > 3 else ""
            reasons.append(f"Overlapping cast ({preview_cast}{suffix})")
        if matched_plot_terms:
            quoted = ", ".join(f"'{t}'" for t in matched_plot_terms)
            reasons.append(f"Similar plot description ({quoted})")
        if same_type and self.df.at[rec_idx, "type"]:
            reasons.append(f"Same content type ({self.df.at[rec_idx, 'type']})")

        explanation_text = "; ".join(reasons) if reasons else "Matched via overall metadata profile"

        return {
            "title": str(self.df.at[rec_idx, "title"]),
            "weighted_score": float(total_score),
            "match_percentage": round(total_score * 100.0, 1),
            "raw_similarities": raw_sims,
            "weighted_contributions": weighted_contribs,
            "matched_genres": matched_genres,
            "matched_cast": matched_cast,
            "matched_directors": matched_directors,
            "matched_plot_terms": matched_plot_terms,
            "same_type": bool(same_type),
            "explanation": explanation_text,
        }

    def recommend_movie(
        self,
        title: str,
        top_n: int = 5,
        filters: Mapping[str, Any] | None = None,
        *,
        content_type: str | None = None,
        release_year: int | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> pd.DataFrame:
        """Recommend top-N similar titles with optional filtering and explanations.

        Args:
            title: Title to search for (case-insensitive, whitespace-trimmed).
            top_n: Maximum number of recommendations to return.
            filters: Optional dictionary supporting ``type``, ``genre``,
                ``min_year``, ``max_year``, and ``rating``.
            content_type: Optional content type to disambiguate duplicate titles.
            release_year: Optional release year to disambiguate duplicate titles.
            weights: Optional custom per-field weights overriding instance defaults.

        Returns:
            A DataFrame with columns ``OUTPUT_COLUMNS``. On invalid or unknown
            titles, returns an empty DataFrame with diagnostic metadata in
            ``result.attrs``.
        """
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
            raise ValueError(f"top_n must be a positive integer, got {top_n!r}.")

        active_weights = (
            normalize_weights(weights) if weights is not None else self.weights
        )

        resolution = self.resolve_title(
            title=title,
            content_type=content_type,
            release_year=release_year,
        )

        if resolution.status != "ok" or resolution.query_idx is None:
            empty = pd.DataFrame(columns=OUTPUT_COLUMNS)
            empty.attrs = {
                "status": resolution.status,
                "message": resolution.message,
                "suggestions": resolution.suggestions,
                "duplicate_candidates": resolution.duplicate_candidates,
                "query": None,
                "weights": active_weights,
                "filters": dict(filters) if filters else {},
                "details": [],
            }
            return empty

        query_idx = resolution.query_idx
        candidate_mask = self._build_filter_mask(query_idx=query_idx, filters=filters)
        candidate_indices = np.flatnonzero(candidate_mask)

        if len(candidate_indices) == 0:
            empty = pd.DataFrame(columns=OUTPUT_COLUMNS)
            empty.attrs = {
                "status": "no_matches_after_filter",
                "message": "No catalog titles matched the supplied filters.",
                "suggestions": [],
                "duplicate_candidates": resolution.duplicate_candidates,
                "query": self._row_summary(query_idx),
                "weights": active_weights,
                "filters": dict(filters) if filters else {},
                "details": [],
            }
            return empty

        per_field_sims = self._compute_field_similarities(query_idx, active_weights)
        total_scores = np.zeros(len(self.df), dtype=np.float64)
        for field, weight in active_weights.items():
            if weight > 0.0:
                total_scores += weight * per_field_sims[field]

        candidate_scores = total_scores[candidate_indices]
        # Stable descending sort ensures deterministic ordering across exact score ties.
        ranked_pos = np.argsort(-candidate_scores, kind="mergesort")[:top_n]
        top_indices = candidate_indices[ranked_pos]

        details = [
            self.explain_pair(query_idx, int(rec_idx), per_field_sims, active_weights)
            for rec_idx in top_indices
        ]

        result = self.df.iloc[top_indices][
            ["title", "type", "release_year", "listed_in", "description", "director"]
        ].copy()
        result["Match_Score"] = [f"{item['match_percentage']:.1f}%" for item in details]
        result["Explanation"] = [item["explanation"] for item in details]
        result = result.reset_index(drop=True)

        result.attrs = {
            "status": "ok",
            "message": resolution.message,
            "ambiguous": resolution.ambiguous,
            "suggestions": [],
            "duplicate_candidates": resolution.duplicate_candidates,
            "query": self._row_summary(query_idx),
            "weights": active_weights,
            "filters": dict(filters) if filters else {},
            "details": details,
        }
        return result


@lru_cache(maxsize=4)
def get_default_recommender(
    csv_path: str | Path = _DEFAULT_DATASET_PATH,
) -> NetflixRecommender:
    """Return a cached recommender instance so vectorizers are fit only once."""
    return NetflixRecommender.from_csv(csv_path)


def recommend_movie(
    title: str,
    top_n: int = 5,
    filters: Mapping[str, Any] | None = None,
    *,
    recommender: NetflixRecommender | None = None,
    content_type: str | None = None,
    release_year: int | None = None,
    weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Convenience function preserving the top-level ``recommend_movie`` API.

    Uses a cached ``NetflixRecommender`` when ``recommender`` is not provided so
    TF-IDF vectorization is performed once and reused across queries.
    """
    engine = recommender if recommender is not None else get_default_recommender()
    return engine.recommend_movie(
        title=title,
        top_n=top_n,
        filters=filters,
        content_type=content_type,
        release_year=release_year,
        weights=weights,
    )
