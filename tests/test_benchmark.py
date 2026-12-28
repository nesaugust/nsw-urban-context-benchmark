import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from validate_benchmark import SAMPLE, load_tasks, structural_checks

ROOT = Path(__file__).resolve().parents[1]


def test_structure():
    failed = [n for n, ok in structural_checks(load_tasks(), pd.read_csv(SAMPLE, low_memory=False)).items() if not ok]
    assert failed == []


@pytest.mark.xfail(reason="Known issue: rebuild tasks 1, 2, 4 and 6 with the temperature column mapped", strict=True)
def test_temperature_is_populated():
    temperatures = {i["context"]["weather"]["temperature_c"] for i in load_tasks()[1]}
    assert len(temperatures) > 1


def test_no_api_keys_in_code():
    pattern = re.compile(r"API_KEY\s*=\s*[\"'](?!your_)[A-Za-z0-9._-]{16,}")
    for path in [*ROOT.glob("*.py"), *ROOT.glob("scripts/*.py")]:
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_app_runs():
    assert not AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run().exception
