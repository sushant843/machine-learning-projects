"""End-to-end Streamlit UI tests for app.py using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_DIR / "app.py"
DATASET_PATH = PROJECT_DIR / "data" / "netflix_titles.csv"
STREAMLIT_AVAILABLE = importlib.util.find_spec("streamlit") is not None


@unittest.skipUnless(
    STREAMLIT_AVAILABLE and DATASET_PATH.exists(),
    "Streamlit and dataset are required for UI tests.",
)
class TestStreamlitApp(unittest.TestCase):
    """Verify required search flows and UI behavior in app.py."""

    def _run_search(self, query: str):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual([t.value for t in at.title], ["Movie Recommendation System"])

        at.text_input[0].set_value(query)
        at.button[0].click().run()
        self.assertFalse(at.exception)
        return at

    def test_inception_displays_details_and_five_recommendations(self) -> None:
        at = self._run_search("Inception")
        subheaders = [s.value for s in at.subheader]
        self.assertIn("Inception", subheaders)
        self.assertIn("Top 5 Similar Recommendations", subheaders)
        self.assertEqual(len(at.progress), 5)

        rendered_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("Christopher Nolan", rendered_md)
        self.assertIn("Metadata Match Score", rendered_md)

    def test_layla_majnun_case_insensitive_with_whitespace(self) -> None:
        at = self._run_search("  layla majnun  ")
        subheaders = [s.value for s in at.subheader]
        self.assertIn("Layla Majnun", subheaders)
        self.assertIn("Top 5 Similar Recommendations", subheaders)
        self.assertEqual(len(at.progress), 5)

    def test_death_note_requires_duplicate_disambiguation(self) -> None:
        at = self._run_search("Death Note")
        self.assertEqual(len(at.selectbox), 1)
        # Details and recommendations must wait until the user chooses type and year.
        self.assertEqual(len(at.progress), 0)

        tv_option = next(opt for opt in at.selectbox[0].options if "TV Show" in opt)
        at.selectbox[0].set_value(tv_option).run()
        self.assertFalse(at.exception)
        self.assertIn("DEATH NOTE", [s.value for s in at.subheader])
        self.assertEqual(len(at.progress), 5)

    def test_unknown_title_shows_exact_unavailable_message(self) -> None:
        at = self._run_search("Title That Does Not Exist Anywhere 999")
        self.assertEqual(
            [w.value for w in at.warning],
            ["Sorry, this title is not available in our dataset."],
        )
        self.assertEqual(len(at.progress), 0)

    def test_empty_search_shows_validation_warning(self) -> None:
        at = self._run_search("   ")
        self.assertEqual(len(at.warning), 1)
        self.assertEqual(len(at.progress), 0)


if __name__ == "__main__":
    unittest.main()
