"""The web demo starts without an exception.  Run:  python -m pytest -q"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_app_runs_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
