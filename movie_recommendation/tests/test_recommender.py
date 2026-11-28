"""Unit and integration tests for the Netflix content-based recommender."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

# Allow running tests directly from either movie_recommendation/ or repo root.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.evaluation import evaluate_catalog, genre_overlap_precision_at_k
from src.feature_engineering import build_feature_matrices
from src.preprocessing import preprocess_titles
from src.recommender import (
    DEFAULT_WEIGHTS,
    OUTPUT_COLUMNS,
    NetflixRecommender,
    normalize_weights,
    recommend_movie,
)

DATASET_PATH = PROJECT_DIR / "data" / "netflix_titles.csv"


def _build_synthetic_catalog() -> pd.DataFrame:
    """Create a small deterministic catalog covering edge cases."""
    return pd.DataFrame(
        [
            {
                "show_id": "s1",
                "type": "Movie",
                "title": "Alpha Heist",
                "director": "John Smith",
                "cast": (
                    "Actor One, Actor Two, Actor Three, Actor Four, Actor Five, "
                    "Actor Six, Actor Seven, Actor Eight, Actor Nine, Actor Ten, "
                    "Eleventh HiddenActor"
                ),
                "release_year": 2020,
                "rating": "PG-13",
                "listed_in": "Action & Adventure, Thrillers",
                "description": "A crew is not alone during a midnight vault heist.",
            },
            {
                "show_id": "s2",
                "type": "Movie",
                "title": "Beta Vault",
                "director": "John Travolta",
                "cast": "Eleventh HiddenActor, Actor One",
                "release_year": 2021,
                "rating": "R",
                "listed_in": "Action & Adventure, Thrillers",
                "description": "They are not alone in a midnight vault heist.",
            },
            {
                "show_id": "s3",
                "type": "Movie",
                "title": "Gamma Comedy",
                "director": "John Smith",
                "cast": "Actor Two, Actor Twelve",
                "release_year": 2018,
                "rating": "PG",
                "listed_in": "Comedies",
                "description": "A lighthearted family picnic goes wrong.",
            },
            {
                "show_id": "s4",
                "type": "TV Show",
                "title": "Delta Sci-Fi",
                "director": None,
                "cast": None,
                "release_year": 2019,
                "rating": "TV-14",
                "listed_in": "Sci-Fi & Fantasy, TV Dramas",
                "description": "Scientists explore a distant galaxy together.",
            },
            {
                "show_id": "s5",
                "type": "TV Show",
                "title": "Epsilon Empty",
                "director": None,
                "cast": None,
                "release_year": 2015,
                "rating": "TV-MA",
                "listed_in": "Documentaries",
                "description": "An archival look at ancient desert architecture.",
            },
            {
                "show_id": "s6",
                "type": "Movie",
                "title": "Duplicate Name",
                "director": "Jane Doe",
                "cast": "Actor One",
                "release_year": 2017,
                "rating": "R",
                "listed_in": "Horror Movies",
                "description": "A haunted house traps an investigative journalist.",
            },
            {
                "show_id": "s7",
                "type": "TV Show",
                "title": "duplicate name",
                "director": "Jane Doe",
                "cast": "Actor Thirteen",
                "release_year": 2006,
                "rating": "TV-14",
                "listed_in": "Anime Series, Crime TV Shows",
                "description": "A detective investigates mysterious supernatural crimes.",
            },
            {
                "show_id": "s8",
                "type": "Movie",
                "title": "Same Plot Twin",
                "director": "Jane Doe",
                "cast": "Actor Fourteen",
                "release_year": 2017,
                "rating": "R",
                "listed_in": "Horror Movies",
                "description": "A haunted house traps an investigative journalist.",
            },
        ]
    )


class TestFeatureEngineeringAndWeights(unittest.TestCase):
    """Verify preprocessing invariants, feature isolation, and weight normalization."""

    def setUp(self) -> None:
        self.synthetic_df = _build_synthetic_catalog()
        self.cleaned = preprocess_titles(self.synthetic_df)
        self.features = build_feature_matrices(self.cleaned, description_min_df=1)

    def test_cast_limited_to_first_10_actors(self) -> None:
        cast_vocab = self.features.vectorizers["cast"].vocabulary_
        # Alpha Heist lists Eleventh HiddenActor at position 11; Beta Vault lists it at position 1.
        alpha_cast_tokens = self.cleaned.loc[0, "cast_tokens"].split()
        self.assertEqual(len(alpha_cast_tokens), 10)
        self.assertNotIn("eleventh_hiddenactor", alpha_cast_tokens)
        self.assertIn("eleventh_hiddenactor", cast_vocab)

    def test_multiword_names_do_not_collide_on_first_name(self) -> None:
        dir_vocab = self.features.vectorizers["director"].vocabulary_
        self.assertIn("john_smith", dir_vocab)
        self.assertIn("john_travolta", dir_vocab)
        self.assertNotIn("john", dir_vocab)

    def test_meaningful_words_preserved_in_plot_descriptions(self) -> None:
        desc_vocab = self.features.vectorizers["description"].vocabulary_
        self.assertIn("not", desc_vocab)
        self.assertIn("alone", desc_vocab)
        self.assertIn("not alone", desc_vocab)

    def test_missing_director_and_cast_do_not_falsely_match(self) -> None:
        rec = NetflixRecommender(self.synthetic_df, description_min_df=1)
        recs = rec.recommend_movie("Delta Sci-Fi", top_n=3)
        details = recs.attrs["details"]
        epsilon_detail = next(d for d in details if d["title"] == "Epsilon Empty")
        self.assertEqual(epsilon_detail["raw_similarities"]["director"], 0.0)
        self.assertEqual(epsilon_detail["raw_similarities"]["cast"], 0.0)

    def test_weight_normalization_and_validation(self) -> None:
        normed = normalize_weights({"genre": 60, "description": 40})
        self.assertAlmostEqual(sum(normed.values()), 1.0)
        self.assertAlmostEqual(normed["genre"], 0.6)
        self.assertAlmostEqual(normed["description"], 0.4)
        self.assertEqual(normed["cast"], 0.0)

        with self.assertRaises(ValueError):
            normalize_weights({"unknown_field": 1.0})
        with self.assertRaises(ValueError):
            normalize_weights({"genre": -0.2, "description": 1.0})
        with self.assertRaises(ValueError):
            normalize_weights({"genre": 0.0, "description": 0.0})


class TestSyntheticRecommenderBehavior(unittest.TestCase):
    """Test core ranking, disambiguation, filtering, and error handling."""

    def setUp(self) -> None:
        self.rec = NetflixRecommender(_build_synthetic_catalog(), description_min_df=1)

    def test_case_insensitive_and_whitespace_lookup_excludes_self(self) -> None:
        recs = self.rec.recommend_movie("  alpha heist  ", top_n=5)
        self.assertEqual(list(recs.columns), OUTPUT_COLUMNS)
        self.assertNotIn("Alpha Heist", recs["title"].tolist())
        self.assertEqual(recs.iloc[0]["title"], "Beta Vault")

    def test_duplicate_title_disambiguation_by_type_and_year(self) -> None:
        movie_recs = self.rec.recommend_movie(
            "Duplicate Name",
            top_n=3,
            content_type="Movie",
            release_year=2017,
        )
        self.assertEqual(movie_recs.attrs["query"]["type"], "Movie")
        self.assertEqual(movie_recs.attrs["query"]["release_year"], 2017)
        self.assertEqual(movie_recs.iloc[0]["title"], "Same Plot Twin")

        show_recs = self.rec.recommend_movie(
            "Duplicate Name",
            top_n=3,
            content_type="TV Show",
            release_year=2006,
        )
        self.assertEqual(show_recs.attrs["query"]["type"], "TV Show")
        self.assertEqual(show_recs.attrs["query"]["release_year"], 2006)
        self.assertNotIn("duplicate name", show_recs["title"].tolist())

    def test_self_excluded_even_with_identical_description_and_metadata(self) -> None:
        recs = self.rec.recommend_movie(
            "Duplicate Name",
            top_n=3,
            content_type="Movie",
            release_year=2017,
        )
        self.assertNotIn("Duplicate Name", recs["title"].tolist())

    def test_unknown_empty_and_invalid_inputs_handled_gracefully(self) -> None:
        empty_res = self.rec.recommend_movie("   ")
        self.assertTrue(empty_res.empty)
        self.assertEqual(empty_res.attrs["status"], "invalid_input")

        none_res = self.rec.recommend_movie(None)  # type: ignore[arg-type]
        self.assertTrue(none_res.empty)
        self.assertEqual(none_res.attrs["status"], "invalid_input")

        partial_res = self.rec.recommend_movie("Alpha")
        self.assertTrue(partial_res.empty)
        self.assertEqual(partial_res.attrs["status"], "not_found")
        self.assertIn("Alpha Heist", partial_res.attrs["suggestions"])

        missing_res = self.rec.recommend_movie("Nonexistent Film XYZ")
        self.assertTrue(missing_res.empty)
        self.assertEqual(missing_res.attrs["status"], "not_found")

    def test_filtering_applied_before_top_n_truncation(self) -> None:
        # Even though movies dominate top global results, filtering to TV Shows
        # before top_n must still surface all valid TV Show matches.
        tv_recs = self.rec.recommend_movie(
            "Alpha Heist",
            top_n=2,
            filters={"type": "TV Show", "min_year": 2015, "max_year": 2020},
        )
        self.assertEqual(len(tv_recs), 2)
        self.assertTrue((tv_recs["type"] == "TV Show").all())
        self.assertTrue((tv_recs["release_year"] >= 2015).all())
        self.assertTrue((tv_recs["release_year"] <= 2020).all())

    def test_scores_sorted_descending_and_explanations_populated(self) -> None:
        recs = self.rec.recommend_movie("Alpha Heist", top_n=4)
        scores = [d["weighted_score"] for d in recs.attrs["details"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(recs["Explanation"].str.len().gt(0).all())
        for detail in recs.attrs["details"]:
            self.assertEqual(set(detail["raw_similarities"].keys()), set(DEFAULT_WEIGHTS.keys()))
            self.assertEqual(set(detail["weighted_contributions"].keys()), set(DEFAULT_WEIGHTS.keys()))


@unittest.skipUnless(DATASET_PATH.exists(), "Netflix CSV dataset is required for integration tests")
class TestNetflixDatasetIntegration(unittest.TestCase):
    """Integration tests executed directly on data/netflix_titles.csv."""

    recommender: NetflixRecommender

    @classmethod
    def setUpClass(cls) -> None:
        cls.recommender = NetflixRecommender.from_csv(DATASET_PATH)

    def test_known_titles_and_consistent_ranking(self) -> None:
        recs = self.recommender.recommend_movie("3 Idiots", top_n=5)
        self.assertEqual(len(recs), 5)
        self.assertEqual(list(recs.columns), OUTPUT_COLUMNS)
        self.assertEqual(recs.iloc[0]["title"], "PK")

        # Repeated queries must produce deterministic identical output.
        recs_repeat = self.recommender.recommend_movie("3 Idiots", top_n=5)
        pd.testing.assert_frame_equal(recs, recs_repeat)

    def test_real_duplicate_title_death_note_disambiguation(self) -> None:
        movie_recs = self.recommender.recommend_movie(
            "Death Note", top_n=3, content_type="Movie", release_year=2017
        )
        show_recs = self.recommender.recommend_movie(
            "Death Note", top_n=3, content_type="TV Show", release_year=2006
        )
        self.assertEqual(movie_recs.attrs["query"]["type"], "Movie")
        self.assertEqual(show_recs.attrs["query"]["type"], "TV Show")
        self.assertNotEqual(
            movie_recs["title"].tolist(), show_recs["title"].tolist()
        )

    def test_real_trailing_whitespace_title_and_regex_safe_suggestions(self) -> None:
        # 'Consequences\xa0' in CSV has trailing non-breaking space; trimmed lookup works.
        recs = self.recommender.recommend_movie("Consequences", top_n=3)
        self.assertEqual(len(recs), 3)

        # Regex characters in unknown queries must not raise re.error.
        paren_miss = self.recommender.recommend_movie("Dark (20")
        self.assertTrue(paren_miss.empty)
        self.assertEqual(paren_miss.attrs["status"], "not_found")

    def test_real_filtering_combinations(self) -> None:
        recs = self.recommender.recommend_movie(
            "Inception",
            top_n=5,
            filters={
                "type": "Movie",
                "genre": "Sci-Fi",
                "min_year": 2000,
                "max_year": 2020,
                "rating": ["PG-13", "R"],
            },
        )
        self.assertEqual(len(recs), 5)
        self.assertTrue((recs["type"] == "Movie").all())
        self.assertTrue(recs["listed_in"].str.contains("Sci-Fi", case=False).all())
        self.assertTrue(((recs["release_year"] >= 2000) & (recs["release_year"] <= 2020)).all())

    def test_convenience_function_and_proxy_evaluation(self) -> None:
        recs = recommend_movie("Layla Majnun", top_n=3, recommender=self.recommender)
        self.assertEqual(len(recs), 3)

        single_eval = genre_overlap_precision_at_k(self.recommender, "Layla Majnun", k=5)
        self.assertGreaterEqual(single_eval["precision_any_overlap"], 0.0)
        self.assertLessEqual(single_eval["precision_any_overlap"], 1.0)

        summary = evaluate_catalog(
            self.recommender,
            sample_titles=["Layla Majnun", "Inception", "Stranger Things", "3 Idiots"],
            k=5,
        )
        self.assertEqual(summary.num_queries, 4)
        self.assertGreater(summary.precision_at_k_any_overlap, 0.0)
        self.assertIn("proxy", summary.limitations.lower())


if __name__ == "__main__":
    unittest.main()
