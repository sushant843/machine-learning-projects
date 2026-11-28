# Netflix Movie & TV Show Recommendation System

A modular, content-based recommendation engine built over the Netflix catalog ([`data/netflix_titles.csv`](data/netflix_titles.csv), `8,807` movies and TV shows). The engine represents five metadata fields separately (**genres**, **plot description**, **cast**, **director**, and **content type**), computes **configurable weighted cosine similarity on demand** without materializing an `O(N²)` dense matrix, supports **pre-ranking metadata filters** and **duplicate-title disambiguation**, and produces **deterministic explanations** alongside structured breakdowns ready for a Streamlit frontend.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset Overview](#dataset-overview)
  - [Content Type Distribution](#content-type-distribution)
  - [Feature Dictionary](#feature-dictionary)
  - [Exploratory Findings](#exploratory-findings)
- [Improved Architecture & Methodology](#improved-architecture--methodology)
  - [1. Preprocessing & Normalization (`src/preprocessing.py`)](#1-preprocessing--normalization-srcpreprocessingpy)
  - [2. Separate Per-Field Feature Engineering (`src/feature_engineering.py`)](#2-separate-per-field-feature-engineering-srcfeature_engineeringpy)
  - [3. Weighted Similarity & On-Demand Scoring (`src/recommender.py`)](#3-weighted-similarity--on-demand-scoring-srcrecommenderpy)
  - [4. Title Resolution, Disambiguation & Optional Filtering](#4-title-resolution-disambiguation--optional-filtering)
  - [5. Deterministic Explanations & Streamlit Exposure](#5-deterministic-explanations--streamlit-exposure)
- [Verified Example Outputs](#verified-example-outputs)
- [Evaluation Methodology & Results (`src/evaluation.py`)](#evaluation-methodology--results-srcevaluationpy)
- [Tech Stack](#tech-stack)
- [Installation & Local Execution](#installation--local-execution)
- [Deploy to Streamlit Community Cloud](#deploy-to-streamlit-community-cloud)
- [Remaining Limitations & Next Steps](#remaining-limitations--next-steps)

---

## Project Overview

A self-contained Netflix Movie & TV Show search and recommendation application ready to publish as a standalone GitHub repository and deploy to **Streamlit Community Cloud**. Because the dataset contains editorial metadata rather than user watch histories or ratings, the recommender uses **multi-field content-based filtering** across five normalized metadata signals (`description`, `genre`, `cast`, `director`, and `type`).

## Features

- **Dark-Themed Streamlit Interface ([`app.py`](app.py)):** Single-input title search with cached model loading (`@st.cache_resource`), clean detail cards showing available catalog metadata, and top-5 similarity recommendations with `Metadata Match Score` progress bars.
- **Modular Python Package ([`src/`](src/)):** Separates data loading/normalization, per-field TF-IDF vectorization, weighted similarity scoring, and proxy evaluation cleanly from the UI.
- **Per-Field Similarity & Configurable Weights:** Separate sparse TF-IDF matrices for `description` (`35%`), `genre` (`30%`), `cast` (`20%`), `director` (`10%`), and `type` (`5%`), normalized automatically to sum to `1.0`.
- **Fast, Low-Memory Queries:** All five sparse CSR matrices occupy **`3.07 MiB`** combined and compute single-row `linear_kernel` cosine similarities on demand instead of materializing an `8,807 × 8,807` dense matrix (`~591.8 MiB`).
- **Robust Title Lookup & Duplicate Disambiguation:** Case-insensitive, whitespace-trimmed lookup with explicit disambiguation for duplicate titles (`Death Note` Movie 2017 vs. TV Show 2006) and clear feedback when a title is unavailable or empty.
- **Deterministic Explanations:** Surfaces human-readable match reasons from overlapping genres, directors, cast, content type, and shared TF-IDF plot keywords without LLM dependencies.

---

## Project Structure

This directory is organized as a standalone, deployment-ready project root:

```text
netflix-movie-recommender/              # (local folder: movie_recommendation/)
├── .streamlit/
│   └── config.toml                     # Dark theme with Netflix-style red accent
├── data/
│   └── netflix_titles.csv              # Raw Netflix catalog (8,807 rows × 12 columns)
├── src/
│   ├── __init__.py                     # Public package exports
│   ├── preprocessing.py                # CSV loading, cleaning, atomic entity & plot normalization
│   ├── feature_engineering.py          # Separate TF-IDF vectorizers & sparse CSR matrices
│   ├── recommender.py                  # NetflixRecommender, filtering, disambiguation & explanations
│   └── evaluation.py                   # Proxy Precision@K evaluation & limitations reporting
├── tests/
│   ├── test_app.py                     # Streamlit UI tests (AppTest)
│   └── test_recommender.py             # Unit and dataset integration tests (unittest)
├── app.py                              # Streamlit entrypoint (repository root)
├── main.ipynb                          # Optional experimentation & evaluation notebook
├── requirements.txt                    # Deployment Python dependencies
├── .gitignore                          # Excludes virtual environments, caches, and secrets
└── README.md                           # Project documentation
```

---

## Dataset Overview

The dataset at [`data/netflix_titles.csv`](data/netflix_titles.csv) contains **8,807 Netflix titles** across **12 columns** (`~3.40 MB`).

### Content Type Distribution

| `type` | Count | Percentage |
| :--- | :---: | :---: |
| `Movie` | 6,131 | 69.62% |
| `TV Show` | 2,676 | 30.38% |
| **Total** | **8,807** | **100.00%** |

### Feature Dictionary

| Column | Type | Missing | Unique | Used in Model | Range / Notes | Description |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `show_id` | `str` | 0 | 8,807 | No | `s1` – `s8807` | Unique Netflix catalog identifier |
| `type` | `str` | 0 | 2 | **Yes (5%)** | `Movie`, `TV Show` | Content format classification |
| `title` | `str` | 0 | 8,807 | **Lookup key** | 8,802 unique lowercase | Title of the movie or TV show |
| `director` | `str` | 2,634 | 4,528 | **Yes (10%)** | Atomic full-name tokens | Comma-separated director name(s) |
| `cast` | `str` | 825 | 7,692 | **Yes (20%)** | First 10 actors, atomic tokens | Comma-separated cast list |
| `country` | `str` | 831 | 748 | No | 126 unique individual countries | Country/countries of production |
| `date_added` | `str` | 10 | 1,767 | No | `2008-01-01` – `2021-09-25` | Date added to Netflix |
| `release_year` | `int64` | 0 | 74 | **Filter / Disambig.** | `1925` – `2021` (median: `2017`) | Original release year |
| `rating` | `str` | 4 | 17 | **Filter** | `TV-MA`, `TV-14`, `R`, `PG-13`, etc. | Content maturity rating |
| `duration` | `str` | 3 | 220 | No | `3`–`312 min`; `1`–`17` seasons | Movie runtime or TV show season count |
| `listed_in` | `str` | 0 | 514 | **Yes (30%)** | 42 unique individual categories | Comma-separated Netflix genres |
| `description` | `str` | 0 | 8,775 | **Yes (35%)** | Unigram + bigram TF-IDF | Editorial plot summary |

### Exploratory Findings

Inspecting [`data/netflix_titles.csv`](data/netflix_titles.csv) surfaced several data characteristics handled explicitly by [`src/preprocessing.py`](src/preprocessing.py):

- **Missing Metadata:** `director` is missing in `29.91%` (`2,634`) of records, `country` in `9.44%` (`831`), and `cast` in `9.37%` (`825`). Filling missing text with `""` preserves all `8,807` rows while keeping missing-field vectors all-zero so unknown directors/casts never falsely match each other.
- **Leading/Trailing Whitespace:** Row `s6530` (`Consequences\xa0`) includes a trailing non-breaking space; `.str.strip()` normalizes lookup keys cleanly.
- **Name Suffixes & Cast Length:** Cast lists range up to `50` actors (median `8`, 75th percentile `10`). Comma suffixes such as `, Jr.` (`Louis Ferrigno, Jr.`, `Tremaine Brown, Jr.`) are merged back onto the preceding name before truncating to the **first 10 actors**.
- **Case-Insensitive Duplicate Titles:** Lowercasing `title` yields `5` duplicate pairs (`Love in a Puff`, `Esperando la carroza`, `Sin senos sí hay paraíso`, `FullMetal Alchemist` / `Fullmetal Alchemist`, and `Death Note` / `DEATH NOTE`), including cross-format Movie vs. TV Show adaptations.
- **Rating/Duration Column Shift:** Three Louis C.K. specials (`s5542`, `s5795`, `s5814`) store duration strings (`74 min`, `84 min`, `66 min`) in `rating`; `get_filter_options()` filters `* min` entries out of UI rating choices while keeping raw catalog rows intact.

---

## Improved Architecture & Methodology

```mermaid
flowchart TD
    A["load_dataset() -> preprocess_titles()"] --> B["Build 5 normalized field representations"]
    B --> C1["genre: atomic tag tokens"]
    B --> C2["description: unigrams + bigrams (minimal stop words)"]
    B --> C3["cast: top-10 atomic actor tokens"]
    B --> C4["director: atomic director tokens"]
    B --> C5["type: normalized format token"]
    C1 --> D["build_feature_matrices(): 5 sparse CSR TF-IDF matrices (3.07 MiB total)"]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D
    D --> E["recommend_movie(title, top_n, filters, content_type, release_year, weights)"]
    E --> F{"Title resolved?"}
    F -- "Invalid / Not found" --> G["Return empty DataFrame + partial/fuzzy suggestions in attrs"]
    F -- "OK" --> H["Apply candidate filter mask + self-exclusion BEFORE top_n"]
    H --> I["Compute per-field linear_kernel against queried row on demand"]
    I --> J["Weighted sum -> rank descending -> deterministic Explanation + attrs details"]
```

### 1. Preprocessing & Normalization (`src/preprocessing.py`)

- `load_dataset(csv_path)` loads [`data/netflix_titles.csv`](data/netflix_titles.csv) safely.
- `preprocess_titles(df, max_cast=10)`:
  - Strips whitespace on `title`, drops blank/null titles, fills missing metadata safely with `""`, and coerces `release_year` to nullable `Int64`.
  - Applies Unicode NFKD normalization (`normalize_text`) so accented names fold cleanly (`José Luis Ucha` -> `jose_luis_ucha`).
  - Converts each genre, director, and cast member into a single **atomic token** via `normalize_entity_token()` (e.g., `"John Smith"` -> `"john_smith"`, `"John Travolta"` -> `"john_travolta"`, `"Sci-Fi & Fantasy"` -> `"sci_fi_fantasy"`), preventing unrelated people sharing a first or last name from matching on unigrams.
  - Truncates `cast_list` to the **first 10 listed actors** after keeping `, Jr.` / `, Sr.` / Roman numeral suffixes intact.
  - Cleans plot summaries via `normalize_description()` without removing meaningful words.

### 2. Separate Per-Field Feature Engineering (`src/feature_engineering.py`)

`build_feature_matrices()` fits and stores five reusable `TfidfVectorizer` instances and sparse CSR matrices inside `FeatureMatrices`:

| Field | Strategy | Observed Matrix Shape | Non-Zero Entries | Sparse Memory |
| :--- | :--- | :---: | :---: | :---: |
| `genre` | Atomic tag TF-IDF (`token_pattern=r"[^\s]+"`, L2 norm) | `(8807, 42)` | 19,323 | `260.8 KiB` |
| `description` | Unigrams + bigrams (`min_df=2`, `max_df=0.85`, `sublinear_tf=True`, minimal grammatical stop words) | `(8807, 19947)` | 160,278 | `1912.7 KiB` |
| `cast` | Atomic full-name TF-IDF (first 10 actors, L2 norm) | `(8807, 33466)` | 58,067 | `714.9 KiB` |
| `director` | Atomic full-name TF-IDF (L2 norm) | `(8807, 4987)` | 6,976 | `116.2 KiB` |
| `type` | L2-normalized format token indicator (`1.0` if same format, `0.0` otherwise) | `(8807, 2)` | 8,807 | `137.6 KiB` |
| **Total** | | | **253,451** | **`3.07 MiB`** |

**Why a minimal plot stop-word list?** Scikit-learn's built-in `'english'` stop-word list drops meaningful plot terms such as `not`, `no`, `never`, `nothing`, `alone`, `fire`, `war`, `system`, `two`, and `three`. `MINIMAL_PLOT_STOP_WORDS` removes only grammatical glue words (articles, pure prepositions, basic conjunctions, copulas, and pronouns) so negations (`"not alone"`) and core narrative cues remain searchable and surface cleanly in explanations.

### 3. Weighted Similarity & On-Demand Scoring (`src/recommender.py`)

For a queried item index $q$ and candidate item $i$, the weighted similarity score is:

$$S(q, i) = \sum_{f \in \mathcal{F}} \tilde{w}_f \cdot \langle \mathbf{v}_{f,q}, \mathbf{v}_{f,i} \rangle, \quad \tilde{w}_f = \frac{w_f}{\sum_{k \in \mathcal{F}} w_k}$$

Default field weights (`DEFAULT_WEIGHTS`):

| Field | Default Weight |
| :--- | :---: |
| `description` | `35%` (`0.35`) |
| `genre` | `30%` (`0.30`) |
| `cast` | `20%` (`0.20`) |
| `director` | `10%` (`0.10`) |
| `type` | `5%` (`0.05`) |

- Any non-negative weight mapping can be passed either at initialization (`NetflixRecommender(df, weights=...)`) or per query (`recommend_movie(..., weights=...)`); `normalize_weights()` validates keys/values and normalizes weights to sum to `1.0`.
- Instead of building an `8,807 × 8,807` dense matrix, `_compute_field_similarities()` evaluates `linear_kernel(mat[q:q+1], mat).ravel()` only for active fields (`w > 0` and non-empty query row).
- `Match_Score` formats `S(q, i) × 100` to one decimal place (e.g., `50.3%`)—representing weighted metadata cosine similarity, not a probability or user preference guarantee.

### 4. Title Resolution, Disambiguation & Optional Filtering

`recommend_movie(title, top_n=5, filters=None, *, content_type=None, release_year=None, weights=None)`:

- **Normalization & Validation:** Trims whitespace and matches case-insensitively. Empty or non-string queries return an empty DataFrame with `attrs["status"] = "invalid_input"`.
- **Fallback Suggestions:** Unknown titles run regex-safe substring matching (`regex=False`) supplemented by `difflib.get_close_matches`, storing up to 5 suggestions in `attrs["suggestions"]`.
- **Duplicate Disambiguation:** When multiple rows share a normalized title (such as `Death Note` Movie 2017 vs. `DEATH NOTE` TV Show 2006), optional `content_type` and `release_year` resolve the exact intended entry. All duplicate entries are exposed in `attrs["duplicate_candidates"]`.
- **Pre-Ranking Filtering:** Optional `filters` (`type`, `genre`, `min_year`, `max_year`, `rating`) build a boolean mask **before** `top_n` truncation so valid matches are never dropped by unrelated global top candidates. Inactive filter values (`None`, `""`, `"All"`, `[]`) are ignored automatically for clean UI integration.
- **Self-Exclusion:** Explicitly excludes `query_idx` as well as exact catalog duplicates sharing `(title_normalized, type_normalized, release_year)`.

### 5. Deterministic Explanations & Streamlit Exposure

Each row in the returned DataFrame contains `title`, `type`, `release_year`, `listed_in`, `description`, `director`, `Match_Score`, and `Explanation`. Explanations are built directly from overlapping genres, overlapping directors, overlapping cast members, top shared TF-IDF description n-grams (`q_row.multiply(r_row)`), and content-type parity—without any LLM calls.

For downstream Streamlit integration, `result.attrs["details"]` exposes a list of dictionaries aligned with each recommendation containing:
- `weighted_score`, `match_percentage`
- `raw_similarities` and `weighted_contributions` per field
- `matched_genres`, `matched_cast`, `matched_directors`, `matched_plot_terms`, `same_type`, and `explanation`

Additionally, `recommender.get_filter_options()` exposes sorted catalog `types`, `genres`, `ratings`, `min_year`, and `max_year` for sidebar controls.

---

## Verified Example Outputs

Outputs observed directly from executing [`main.ipynb`](main.ipynb) and dataset checks:

### `recommend_movie("Layla Majnun", top_n=3)`

| `title` | `type` | `release_year` | `Match_Score` | `Explanation` |
| :--- | :---: | :---: | :---: | :--- |
| `Vivah` | Movie | 2006 | `40.0%` | Shares genres (Dramas, International Movies, Romantic Movies); Similar plot description (`'arranged marriage'`); Same content type (Movie) |
| `The Dancer` | Movie | 2011 | `38.1%` | Shares genres (Dramas, International Movies, Romantic Movies); Similar plot description (`'indonesian'`); Same content type (Movie) |
| `The Sinking Of Van Der Wijck` | Movie | 2013 | `37.8%` | Shares genres (Dramas, International Movies, Romantic Movies); Overlapping cast (Reza Rahadian); Similar plot description (`'falls'`); Same content type (Movie) |

### Duplicate Disambiguation (`"Death Note"`, `top_n=3`)

- `content_type="Movie", release_year=2017` -> `Our House` (`37.0%`), `Incarnate` (`36.9%`), `The Witch Files` (`36.8%`)
- `content_type="TV Show", release_year=2006` -> `Durarara!!` (`37.7%`, overlapping cast `Mamoru Miyano`), `One-Punch Man` (`37.0%`), `Revisions` (`36.6%`)

### Filtered Query (`"Inception"`, `filters={'type': 'Movie', 'genre': 'Sci-Fi', 'min_year': 2000, 'max_year': 2020}`)

Returns `Transcendence` (`2014`, `33.5%`, overlapping cast `Cillian Murphy`), `Æon Flux` (`2005`, `32.0%`), `Skyline` (`2010`, `31.5%`), `The Matrix Reloaded` (`2003`, `31.4%`), and `Dragonheart: A New Beginning` (`2000`, `31.2%`).

### Partial Query Fallback (`"Stranger Th"`)

Returns an empty DataFrame with `attrs["status"] = "not_found"` and suggestions `['Stranger Things', 'Beyond Stranger Things', 'Stranger than Fiction', 'Stranger', 'Strange Weather']`.

---

## Evaluation Methodology & Results (`src/evaluation.py`)

Because [`data/netflix_titles.csv`](data/netflix_titles.csv) contains no user ratings, clicks, or watch-history logs, [`src/evaluation.py`](src/evaluation.py) implements **proxy Precision@K** using `listed_in` genre overlap alongside a non-circular description-only baseline (`evaluate_catalog(..., k=5, min_jaccard=0.5, sample_size=100, random_state=42)`):

| Configuration | Queries | Precision@5 (`>=1` shared genre) | Precision@5 (`Jaccard >= 0.5`) | Mean Genre Jaccard | Same Type Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default Multi-Field Weights** | 100 | `1.000` | `0.996` | `0.952` | `1.000` |
| **Description-Only Baseline (`description=1.0`)** | 100 | `0.420` | `0.210` | `0.206` | `0.658` |

> **Evaluation Limitations:** Genre overlap is only a **metadata-alignment proxy**, not ground-truth user relevance. Because `genre` carries `30%` weight in the default formula, `1.000` / `0.996` Precision@5 under genre-based relevance reflects expected alignment with an input feature rather than objective recommendation accuracy. Evaluating the `description=1.0` baseline isolates plot-only similarity against genre alignment (`0.420` `>=1` genre overlap). Real-world quality requires offline user interaction data or online A/B testing.

---

## Tech Stack

Deployment dependencies defined in [`requirements.txt`](requirements.txt):

| Library | Purpose |
| :--- | :--- |
| `streamlit` | Dark-themed search and recommendation web interface ([`app.py`](app.py)) |
| `pandas` | Catalog loading, cleaning, lookup metadata, formatted recommendation DataFrames |
| `numpy` | Dense score aggregation, masking, deterministic `mergesort` ranking |
| `scikit-learn` | Per-field `TfidfVectorizer` and on-demand `linear_kernel` cosine similarity |
| `scipy` | Sparse CSR matrix representation (`scipy.sparse.csr_matrix`) |

---

## Installation & Local Execution

Run all commands from the project root directory (`movie_recommendation/`, or your standalone repository root):

### 1. Create a Virtual Environment & Install Requirements

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Streamlit Application

```bash
streamlit run app.py
```

If using the parent workspace's shared virtual environment inside `machine learning projects/` without activating it:

```powershell
cd movie_recommendation
..\.venv\Scripts\streamlit.exe run app.py
```

The application loads `NetflixRecommender` once via `@st.cache_resource`, locates `data/netflix_titles.csv` relative to `app.py`, disambiguates duplicate titles (such as `Death Note` Movie vs. TV Show) by content type and release year, displays available catalog details, and renders the top 5 recommendations with `Metadata Match Score` progress bars and a similarity-score disclaimer.

### 3. Run Unit & UI Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Optional Notebook Experiments

Open [`main.ipynb`](main.ipynb) in VS Code / your IDE with a Python environment that has `ipykernel` / `nbclient` installed, or execute headless:

```bash
jupyter-execute --inplace main.ipynb
```

### Quick Python Usage

```python
from src import NetflixRecommender

recommender = NetflixRecommender.from_csv("data/netflix_titles.csv")
recs = recommender.recommend_movie(
    "Inception",
    top_n=5,
    filters={"type": "Movie", "genre": "Sci-Fi", "min_year": 2000},
)
print(recs[["title", "release_year", "Match_Score", "Explanation"]])
```

---

## Deploy to Streamlit Community Cloud

Because `app.py`, `requirements.txt`, `data/netflix_titles.csv`, `src/`, and `.streamlit/config.toml` all live cleanly at the project root with path-independent `pathlib.Path` lookups, the folder can be published directly as a standalone GitHub repository:

1. **Push to GitHub:** Upload the contents of `movie_recommendation/` (including `.streamlit/config.toml`, `data/netflix_titles.csv`, `src/`, `app.py`, `requirements.txt`, `.gitignore`, and `README.md`) to a new GitHub repository (for example, `netflix-movie-recommender`). Verify `.venv/` and `__pycache__/` are excluded by `.gitignore`.
2. **Create App on Streamlit Community Cloud:** Sign in at [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. **Configure Deployment Settings:**
   - **Repository:** Select your GitHub repository (e.g., `<your-username>/netflix-movie-recommender`).
   - **Branch:** `main` (or your default branch).
   - **Main file path:** `app.py`
4. **Deploy:** Click **Deploy**. No environment variables, API keys, or `.streamlit/secrets.toml` configuration are required.

---

## Remaining Limitations & Next Steps

1. **No User Behavioral Signals:** Recommendations rely solely on catalog metadata; popularity, collaborative filtering, and personalized watch history are not present in the dataset.
2. **Lexical Matching in Plot Descriptions:** TF-IDF unigrams and bigrams capture exact phrasing (`"arranged marriage"`) rather than deeper semantic paraphrases; dense sentence embeddings could supplement `description` similarity later.
3. **Catalog Genre Granularity:** Netflix's broad tags (e.g. `International Movies` appearing in `2,752` titles) make many same-region titles score similarly on `genre` when plot descriptions are very short.
4. **Excluded Metadata Fields in Scoring:** `country` (`831` missing) and `duration` are not yet included as similarity features, and `release_year` / `rating` act only as filters rather than continuous recency/proximity signals.
5. **Cold-Start / Out-of-Catalog Queries:** Queries must resolve to an existing catalog title (or fallback suggestions); recommending from free-text user mood prompts would require transforming arbitrary query text through the fitted `vectorizers`.
