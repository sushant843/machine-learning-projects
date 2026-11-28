"""Data loading, cleaning, and metadata normalization utilities."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

DEFAULT_TEXT_COLUMNS: tuple[str, ...] = (
    "type",
    "listed_in",
    "director",
    "cast",
    "description",
    "country",
    "rating",
)

MAX_CAST_MEMBERS = 10

_NAME_SUFFIX_PATTERN = re.compile(r",\s+(Jr\.?|Sr\.?|II|III|IV)\b", flags=re.IGNORECASE)
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the Netflix catalog CSV into a DataFrame.

    Args:
        csv_path: Path to the CSV dataset file.

    Returns:
        Raw catalog DataFrame.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path)


def normalize_text(text: object) -> str:
    """Fold Unicode accents to ASCII, collapse whitespace, and lowercase."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", str(text))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return _WHITESPACE_PATTERN.sub(" ", ascii_text).strip().lower()


def normalize_entity_token(name: object) -> str:
    """Convert a multi-word person or genre label into one atomic token.

    For example, ``"Reza Rahadian"`` becomes ``"reza_rahadian"`` so shared first
    or last names across unrelated people never collide as unigrams.
    """
    normalized = normalize_text(name)
    if not normalized:
        return ""
    return _NON_ALNUM_PATTERN.sub("_", normalized).strip("_")


def parse_comma_separated_items(
    raw_value: object,
    max_items: int | None = None,
    merge_name_suffixes: bool = False,
) -> list[str]:
    """Split a comma-separated metadata field into clean stripped items.

    Args:
        raw_value: Raw field value (string, NaN, or None).
        max_items: Optional maximum number of items to keep (e.g., top 10 cast).
        merge_name_suffixes: If True, keep suffixes like ``", Jr."`` attached
            to the preceding name instead of splitting them into separate tokens.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    if merge_name_suffixes:
        text = _NAME_SUFFIX_PATTERN.sub(r" \1", text)

    items = [part.strip() for part in text.split(",") if part.strip()]
    if max_items is not None:
        return items[:max_items]
    return items


def normalize_description(text: object) -> str:
    """Normalize plot description text without stripping meaningful words."""
    normalized = normalize_text(text)
    if not normalized:
        return ""
    # Replace punctuation/hyphens with spaces while keeping alphanumeric terms intact.
    cleaned = _NON_ALNUM_PATTERN.sub(" ", normalized)
    return _WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def _join_entity_tokens(items: list[str]) -> str:
    tokens = [normalize_entity_token(item) for item in items]
    return " ".join(tok for tok in tokens if tok)


def preprocess_titles(
    df: pd.DataFrame,
    max_cast: int = MAX_CAST_MEMBERS,
) -> pd.DataFrame:
    """Clean catalog records and create normalized per-field representations.

    Args:
        df: Raw Netflix titles DataFrame.
        max_cast: Maximum number of leading cast members to retain per title.

    Returns:
        A copy of ``df`` with cleaned display fields, normalized lookup keys,
        and per-field token strings ready for separate TF-IDF vectorization.
    """
    if "title" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'title' column.")

    cleaned = df.copy()
    cleaned["title"] = cleaned["title"].astype("string")
    cleaned = cleaned.dropna(subset=["title"])
    cleaned["title"] = cleaned["title"].str.strip()
    cleaned = cleaned[cleaned["title"] != ""].reset_index(drop=True)

    for col in DEFAULT_TEXT_COLUMNS:
        if col not in cleaned.columns:
            cleaned[col] = ""
        else:
            cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()

    if "release_year" not in cleaned.columns:
        cleaned["release_year"] = pd.NA
    else:
        cleaned["release_year"] = pd.to_numeric(
            cleaned["release_year"], errors="coerce"
        ).astype("Int64")

    cleaned["title_normalized"] = cleaned["title"].str.lower()

    cleaned["genre_list"] = cleaned["listed_in"].apply(parse_comma_separated_items)
    cleaned["director_list"] = cleaned["director"].apply(
        lambda val: parse_comma_separated_items(val, merge_name_suffixes=True)
    )
    cleaned["cast_list"] = cleaned["cast"].apply(
        lambda val: parse_comma_separated_items(
            val, max_items=max_cast, merge_name_suffixes=True
        )
    )

    cleaned["genre_tokens"] = cleaned["genre_list"].apply(_join_entity_tokens)
    cleaned["director_tokens"] = cleaned["director_list"].apply(_join_entity_tokens)
    cleaned["cast_tokens"] = cleaned["cast_list"].apply(_join_entity_tokens)
    cleaned["description_clean"] = cleaned["description"].apply(normalize_description)
    cleaned["type_normalized"] = cleaned["type"].apply(normalize_entity_token)

    return cleaned
