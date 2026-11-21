import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from delhi_bus_reliability import config
from delhi_bus_reliability.api import create_app
from delhi_bus_reliability.cli import app as cli_app
from delhi_bus_reliability.history import save_events


@pytest.fixture
def data_dir(tmp_path, monkeypatch, events):
    monkeypatch.setenv("BUSREL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BUSREL_MODELS_DIR", str(tmp_path / "models"))
    save_events(events, config.events_path())
    return tmp_path


def test_api(data_dir):
    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    summary = client.get("/api/summary").json()
    assert summary[0]["route"] == "9"
    replay = client.get("/api/replay", params={"route": "9", "direction": "up", "day": 101}).json()
    assert len(replay["trips"]) == 12
    assert client.get("/api/days", params={"route": "9"}).json() == [101, 102, 103, 201, 202]
    assert client.get("/api/eta-metrics").status_code == 404
    live = client.get("/api/live").json()
    assert live["available"] is False and "OTD_API_KEY" in live["message"]


def test_cli_analyze(data_dir):
    result = CliRunner().invoke(cli_app, ["analyze", "--route", "9"])
    assert result.exit_code == 0, result.output
    assert "Per route and direction" in result.output


def test_cli_poll_without_key(data_dir, monkeypatch):
    monkeypatch.delenv("OTD_API_KEY", raising=False)
    result = CliRunner().invoke(cli_app, ["poll", "--max-polls", "1"])
    assert result.exit_code == 1
    assert "OTD_API_KEY" in result.output
