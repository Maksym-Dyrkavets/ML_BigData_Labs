"""Автоматизовані тести сервісу: python -m pytest tests -q"""
import pytest

from checks import run_all

RESULTS = run_all()


@pytest.mark.parametrize("scenario,expected,actual,passed", RESULTS, ids=[r[0] for r in RESULTS])
def test_scenario(scenario, expected, actual, passed):
    assert passed, f"{scenario}: очікувано «{expected}», фактично «{actual}»"
