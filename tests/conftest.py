import pytest


@pytest.fixture(autouse=True)
def disable_local_model_for_unit_tests(monkeypatch):
    """Keep unit tests deterministic; provider calls are tested with HTTP mocks."""
    monkeypatch.setenv("USE_LOCAL_MODEL", "false")
    monkeypatch.setenv("MODEL_PROVIDER", "none")
