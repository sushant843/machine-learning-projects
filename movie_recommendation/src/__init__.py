"""Modular content-based Netflix movie and TV show recommendation package."""

from .evaluation import EvaluationSummary, evaluate_catalog, genre_overlap_precision_at_k
from .feature_engineering import FeatureMatrices, build_feature_matrices
from .preprocessing import load_dataset, preprocess_titles
from .recommender import (
    DEFAULT_WEIGHTS,
    OUTPUT_COLUMNS,
    NetflixRecommender,
    normalize_weights,
    recommend_movie,
)

__all__ = [
    "DEFAULT_WEIGHTS",
    "OUTPUT_COLUMNS",
    "EvaluationSummary",
    "FeatureMatrices",
    "NetflixRecommender",
    "build_feature_matrices",
    "evaluate_catalog",
    "genre_overlap_precision_at_k",
    "load_dataset",
    "normalize_weights",
    "preprocess_titles",
    "recommend_movie",
]
