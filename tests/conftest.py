import pytest


@pytest.fixture(autouse=True)
def _isolated_shep_home(tmp_path, monkeypatch):
    """Never touch the real ~/.shep while testing."""
    monkeypatch.setenv("SHEP_HOME", str(tmp_path / "shep_home"))
