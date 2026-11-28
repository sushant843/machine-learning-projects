"""Proxy evaluation metrics and sanity checks for the content-based recommender."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .preprocessing import normalize_entity_token
from .recommender import NetflixRecommender

PROXY_LIMITATIONS_NOTE = (
    "Limitations: Precision@K here uses genre overlap (listed_in) as a heuristic proxy "
    "for relevance because the dataset lacks user ratings, clicks, or watch-history ground truth. "
    "Because genre itself is an input feature (default weight 30%), high genre-overlap scores "
    "demonstrate metadata alignment rather than proven user satisfaction or objective accuracy."
)


@dataclass(frozen=True)
class EvaluationSummary:
    """Summary of proxy ranking metrics across a set of queried titles."""

    k: int
    num_queries: int
    precision_at_k_any_overlap: float
    precision_at_k_jaccard: float
    mean_genre_jaccard: float
    same_type_rate: float
    mean_match_score: float
    limitations: str = PROXY_LIMITATIONS_NOTE


def _normalized_genre_set(genres: Sequence[str]) -> set[str]:
    return {
        tok
        for tok in (normalize_entity_token(g) for g in genres)
        if tok
    }


def genre_jaccard(genres_a: Sequence[str], genres_b: Sequence[str]) -> float:
    """Compute Jaccard similarity between two lists of genre tags."""
    set_a = _normalized_genre_set(genres_a)
    set_b = _normalized_genre_set(genres_b)
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def genre_overlap_precision_at_k(
    recommender: NetflixRecommender,
    title: str,
    k: int = 5,
    min_shared_genres: int = 1,
    min_jaccard: float = 0.5,
    content_type: str | None = None,
    release_year: int | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Compute proxy Precision@K and genre-alignment stats for a single query title."""
    recs = recommender.recommend_movie(
        title,
        top_n=k,
        content_type=content_type,
        release_year=release_year,
        weights=weights,
    )
    if recs.empty:
        return {
            "precision_any_overlap": 0.0,
            "precision_jaccard": 0.0,
            "mean_genre_jaccard": 0.0,
            "same_type_rate": 0.0,
            "mean_match_score": 0.0,
        }

    query_meta = recs.attrs["query"]
    query_idx = int(query_meta["index"])
    query_genres = _normalized_genre_set(recommender.df.at[query_idx, "genre_list"])
    query_type = str(query_meta["type"]).strip().lower()

    any_overlap_hits = 0
    jaccard_hits = 0
    jaccard_scores: list[float] = []
    same_type_hits = 0

    for _, row in recs.iterrows():
        rec_genres = _normalized_genre_set(
            [part.strip() for part in str(row["listed_in"]).split(",") if part.strip()]
        )
        shared = len(query_genres & rec_genres)
        jacc = (
            len(query_genres & rec_genres) / len(query_genres | rec_genres)
            if (query_genres | rec_genres)
            else 0.0
        )
        if shared >= min_shared_genres:
            any_overlap_hits += 1
        if jacc >= min_jaccard:
            jaccard_hits += 1
        jaccard_scores.append(jacc)
        if str(row["type"]).strip().lower() == query_type:
            same_type_hits += 1

    denom = len(recs)
    details = recs.attrs.get("details", [])
    mean_score = (
        float(np.mean([d["weighted_score"] for d in details])) if details else 0.0
    )

    return {
        "precision_any_overlap": any_overlap_hits / denom,
        "precision_jaccard": jaccard_hits / denom,
        "mean_genre_jaccard": float(np.mean(jaccard_scores)),
        "same_type_rate": same_type_hits / denom,
        "mean_match_score": mean_score,
    }


def evaluate_catalog(
    recommender: NetflixRecommender,
    sample_titles: Sequence[str] | None = None,
    k: int = 5,
    min_shared_genres: int = 1,
    min_jaccard: float = 0.5,
    sample_size: int = 100,
    random_state: int = 42,
    weights: Mapping[str, float] | None = None,
) -> EvaluationSummary:
    """Evaluate proxy Precision@K over a sample of catalog titles.

    Args:
        recommender: Fitted ``NetflixRecommender`` instance.
        sample_titles: Optional explicit sequence of query titles. If omitted,
            draws a reproducible random sample of up to ``sample_size`` titles.
        k: Cutoff rank ``K`` for Precision@K.
        min_shared_genres: Minimum overlapping genres required for a binary hit.
        min_jaccard: Minimum genre Jaccard similarity required for strict hits.
        sample_size: Number of titles to sample when ``sample_titles`` is None.
        random_state: RNG seed for reproducible sampling.
        weights: Optional weight configuration to evaluate.
    """
    if sample_titles is None:
        n_available = len(recommender.df)
        n_sample = min(sample_size, n_available)
        rng = np.random.default_rng(random_state)
        chosen_indices = rng.choice(n_available, size=n_sample, replace=False)
        queries = recommender.df.iloc[chosen_indices]
        query_pairs = [
            (str(row["title"]), str(row["type"]), int(row["release_year"]) if row["release_year"] == row["release_year"] else None)
            for _, row in queries.iterrows()
        ]
    else:
        query_pairs = [(str(t), None, None) for t in sample_titles]

    per_query_metrics: list[dict[str, float]] = []
    for title, ctype, ryear in query_pairs:
        res = recommender.resolve_title(title, content_type=ctype, release_year=ryear)
        if res.status != "ok":
            continue
        metrics = genre_overlap_precision_at_k(
            recommender=recommender,
            title=title,
            k=k,
            min_shared_genres=min_shared_genres,
            min_jaccard=min_jaccard,
            content_type=ctype,
            release_year=ryear,
            weights=weights,
        )
        per_query_metrics.append(metrics)

    if not per_query_metrics:
        return EvaluationSummary(
            k=k,
            num_queries=0,
            precision_at_k_any_overlap=0.0,
            precision_at_k_jaccard=0.0,
            mean_genre_jaccard=0.0,
            same_type_rate=0.0,
            mean_match_score=0.0,
        )

    return EvaluationSummary(
        k=k,
        num_queries=len(per_query_metrics),
        precision_at_k_any_overlap=float(
            np.mean([m["precision_any_overlap"] for m in per_query_metrics])
        ),
        precision_at_k_jaccard=float(
            np.mean([m["precision_jaccard"] for m in per_query_metrics])
        ),
        mean_genre_jaccard=float(
            np.mean([m["mean_genre_jaccard"] for m in per_query_metrics])
        ),
        same_type_rate=float(np.mean([m["same_type_rate"] for m in per_query_metrics])),
        mean_match_score=float(
            np.mean([m["mean_match_score"] for m in per_query_metrics])
        ),
    )
