"""Separate per-field feature vectorization for content-based similarity."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

METADATA_FIELDS: tuple[str, ...] = (
    "genre",
    "description",
    "cast",
    "director",
    "type",
)

# Strictly grammatical glue words for plot descriptions. Negations (no, not,
# never, nothing, without, against), numbers, and meaningful content words
# (alone, war, fire, system, family, etc.) are intentionally preserved.
MINIMAL_PLOT_STOP_WORDS: tuple[str, ...] = tuple(
    sorted(
        {
            "a",
            "an",
            "the",
            "and",
            "or",
            "of",
            "in",
            "on",
            "at",
            "to",
            "for",
            "with",
            "by",
            "from",
            "as",
            "into",
            "about",
            "is",
            "am",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "has",
            "have",
            "had",
            "do",
            "does",
            "did",
            "it",
            "its",
            "he",
            "she",
            "they",
            "them",
            "their",
            "his",
            "her",
            "hers",
            "this",
            "that",
            "these",
            "those",
            "who",
            "whom",
            "whose",
            "which",
            "while",
            "when",
            "where",
            "will",
            "would",
            "can",
            "could",
            "also",
        }
    )
)


@dataclass(frozen=True)
class FeatureMatrices:
    """Container holding fitted per-field vectorizers and sparse TF-IDF matrices."""

    vectorizers: dict[str, TfidfVectorizer]
    matrices: dict[str, csr_matrix]

    @property
    def num_titles(self) -> int:
        """Return the number of titles indexed in the feature matrices."""
        first_matrix = next(iter(self.matrices.values()))
        return int(first_matrix.shape[0])

    def memory_usage_bytes(self) -> dict[str, int]:
        """Return CSR sparse-storage memory footprint in bytes per field."""
        return {
            field: int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)
            for field, mat in self.matrices.items()
        }


def _create_atomic_token_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer over pre-normalized single-token entities."""
    # Because rows are L2-normalized, linear_kernel equals cosine similarity,
    # and missing-metadata rows remain all zeros (0.0 similarity with every row).
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=r"[^\s]+",
        norm="l2",
    )


def _create_description_vectorizer(
    num_docs: int,
    min_df: int = 2,
    max_df: float = 0.85,
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer tailored for plot descriptions."""
    effective_min_df = min(min_df, max(1, num_docs))
    effective_max_df = max_df if num_docs >= 5 else 1.0
    return TfidfVectorizer(
        lowercase=True,
        stop_words=list(MINIMAL_PLOT_STOP_WORDS),
        ngram_range=(1, 2),
        min_df=effective_min_df,
        max_df=effective_max_df,
        sublinear_tf=True,
        norm="l2",
    )


def build_feature_matrices(
    df: pd.DataFrame,
    description_min_df: int = 2,
    description_max_df: float = 0.85,
) -> FeatureMatrices:
    """Fit separate TF-IDF vectorizers and transform each metadata field.

    Field strategies:
    - ``genre``: Atomic genre tokens with TF-IDF weighting so rarer genres carry
      stronger signal than broad tags.
    - ``director``: Atomic full-name tokens to avoid first/last-name collisions.
    - ``cast``: Atomic full-name tokens (already capped at the first 10 actors).
    - ``description``: Unigram + bigram TF-IDF with sublinear TF scaling and a
      minimal grammatical stop-word list that preserves negations and content words.
    - ``type``: L2-normalized indicator vector (1.0 for same format, 0.0 otherwise).
    """
    required_columns = {
        "genre_tokens",
        "director_tokens",
        "cast_tokens",
        "description_clean",
        "type_normalized",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame is missing preprocessed columns: {sorted(missing)}. "
            "Run preprocess_titles(df) first."
        )

    num_docs = len(df)
    if num_docs == 0:
        raise ValueError("Cannot build feature matrices from an empty DataFrame.")

    field_columns = {
        "genre": "genre_tokens",
        "description": "description_clean",
        "cast": "cast_tokens",
        "director": "director_tokens",
        "type": "type_normalized",
    }

    vectorizers: dict[str, TfidfVectorizer] = {
        "genre": _create_atomic_token_vectorizer(),
        "description": _create_description_vectorizer(
            num_docs=num_docs,
            min_df=description_min_df,
            max_df=description_max_df,
        ),
        "cast": _create_atomic_token_vectorizer(),
        "director": _create_atomic_token_vectorizer(),
        "type": _create_atomic_token_vectorizer(),
    }

    matrices: dict[str, csr_matrix] = {}
    for field, col in field_columns.items():
        corpus = df[col].fillna("").astype(str)
        # If every document in a field is empty (e.g. a small test subset with no
        # directors), fall back to a zero-width CSR matrix instead of failing.
        if corpus.str.strip().eq("").all():
            matrices[field] = csr_matrix((num_docs, 0), dtype=float)
            continue
        try:
            matrices[field] = vectorizers[field].fit_transform(corpus).tocsr()
        except ValueError:
            # Handles empty vocabulary when min_df filters every description term
            # on tiny synthetic datasets.
            if field == "description" and description_min_df > 1:
                vectorizers[field] = _create_description_vectorizer(
                    num_docs=num_docs,
                    min_df=1,
                    max_df=description_max_df,
                )
                matrices[field] = vectorizers[field].fit_transform(corpus).tocsr()
            else:
                matrices[field] = csr_matrix((num_docs, 0), dtype=float)

    return FeatureMatrices(vectorizers=vectorizers, matrices=matrices)
