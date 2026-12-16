"""Shared fixtures for the bootstrap test suite.

The extended SDG example classes (multi-incident, not-covered,
distractor-negative, contrastive-pair) default to enabled in production,
so any test that runs ``run_sdg`` without expressing interest must not
reach the real teacher: the class counts default to zero (disabled)
here, and the extended tests re-enable them explicitly via
``monkeypatch.setenv``.
"""

import pytest


@pytest.fixture(autouse=True)
def _extended_sdg_classes_disabled(monkeypatch):
    monkeypatch.setenv("SDG_MULTI_INCIDENT_PAIRS", "0")
    monkeypatch.setenv("SDG_MULTI_INCIDENT_PER_PAIR", "1")
    monkeypatch.setenv("SDG_NOT_COVERED_PER_RUNBOOK", "0")
    monkeypatch.setenv("SDG_DISTRACTOR_NEGATIVES_PER_RUNBOOK", "0")
    monkeypatch.setenv("SDG_CONTRASTIVE_PAIRS_PER_RUNBOOK", "0")
    monkeypatch.setenv("SDG_LIST_ENUMERATION_PER_RUNBOOK", "0")
