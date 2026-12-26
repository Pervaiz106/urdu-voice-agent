from datetime import timedelta

import pytest

from app import config, services


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Every test gets its own empty database and no real API keys."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "LANGFUSE_PUBLIC_KEY", "")


@pytest.fixture
def open_day():
    d = services.now().date() + timedelta(days=1)
    while d.weekday() in config.CLOSED_WEEKDAYS:
        d += timedelta(days=1)
    return d.isoformat()
