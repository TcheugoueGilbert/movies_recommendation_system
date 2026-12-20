"""Smoke test of the Streamlit UI using Streamlit's headless AppTest runner."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
ART = APP.parents[1] / "artifacts" / "matrix.npz"
pytestmark = pytest.mark.skipif(not ART.exists(), reason="model not trained")


def test_app_renders_without_exception():
    at = st_testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.endswith("Movie Recommender")
    assert len(at.tabs) == 3


def test_app_recommends_for_selected_movie():
    at = st_testing.AppTest.from_file(str(APP), default_timeout=60).run()
    at.multiselect[0].set_value(["Toy Story"]).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Toy Story 3" in text or "Toy Story 2" in text
