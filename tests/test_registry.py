"""Integration checks with real CPU weights and isolated version storage."""
import pytest
import torch

from predictive_intelligence.model import RULModel
from predictive_intelligence.registry import Registry, atomic_json


@pytest.fixture
def registry(tmp_path):
    store = Registry(tmp_path)

    def candidate(version, mae=10, passed=True, split="fleet"):
        directory = tmp_path / "versions" / version
        directory.mkdir(parents=True)
        model = RULModel()
        torch.save(model.state_dict(), directory / "model.pt")
        atomic_json(directory / "metadata.json", {
            "version": version, "split_fingerprint": split,
            "source": "SYNTHETIC DEMO", "window": 10, "feature_size": 63,
            "normalizer": {"mean": [0.] * 63, "scale": [1.] * 63},
            "reference_sensors": [[0.] * 21, [1.] * 21],
            "validation_baseline_mae": 25,
            "gate": {"passed": passed, "policy": {"max_validation_mae": 30}},
            "metrics": {"validation": {"unit_held_out_mae": mae}},
        })

    candidate("first")
    candidate("better", 8)
    candidate("failed", 6, False)
    candidate("incomparable", 5, split="different")
    candidate("baseline_loser", 26)
    return store


def test_promotion_rechecks_evidence_and_requires_exact_approval(registry):
    for name, approval in [("first", "yes"), ("failed", "failed"),
                           ("baseline_loser", "baseline_loser"), ("../bad", "../bad")]:
        with pytest.raises(ValueError):
            registry.promote(name, approval)
        assert registry.state()["champion"] is None
    registry.promote("better", "better")
    for name in ("incomparable", "first"):
        with pytest.raises(ValueError):
            registry.promote(name, name)
    assert registry.state()["champion"] == "better"


def test_rollback_restores_actual_prior_weights(registry):
    registry.promote("first", "first")
    original, _, _ = registry.load_version("first")
    registry.promote("better", "better")
    registry.promote("better", "better")
    with pytest.raises(ValueError):
        registry.rollback("better")
    assert registry.state()["champion"] == "better"
    state = registry.rollback("first")
    assert state["previous"] == "better"
    assert [entry["action"] for entry in state["history"]] == ["promote", "promote", "rollback"]
    restored, metadata = registry.load_champion()
    assert metadata["version"] == "first"
    for before, after in zip(original.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(before, after)


def test_failed_external_alias_keeps_local_champion(registry, monkeypatch):
    registry.promote("first", "first")
    before = registry.state()

    def unavailable(*args):
        raise ConnectionError("tracking service unavailable")

    monkeypatch.setattr(registry, "_alias", unavailable)
    with pytest.raises(ConnectionError):
        registry.promote("better", "better")
    assert registry.state() == before


def test_api_isolates_inference_and_rejects_replayed_cycles(registry, monkeypatch):
    from fastapi.testclient import TestClient
    from predictive_intelligence.api import app
    from predictive_intelligence.data import Event

    monkeypatch.setenv("PI_AUTOREPLAY", "0")
    monkeypatch.setenv("PI_ARTIFACTS", str(registry.root))
    first = Event(1, 1, (0.,) * 3, (0.,) * 21, source="SYNTHETIC DEMO").payload()
    second = {**first, "cycle": 2, "sensors": [1.] * 21}
    with TestClient(app) as client:
        assert client.get("/health").json()["simulated"] is True
        assert client.get("/ready").status_code == 503
        assert client.post("/api/infer", json=first).status_code == 503
    registry.promote("first", "first")
    with TestClient(app) as client:
        assert client.get("/ready").json()["model_version"] == "first"
        assert client.post("/api/telemetry", json={**first, "simulated": False}).status_code == 422
        assert client.post("/api/infer", json={"events": [second, first]}).status_code == 422
        expected = client.post("/api/infer", json={"events": [first, second]}).json()
        assert client.get("/api/state").json()["events"] == 0
        assert client.post("/api/telemetry", json=first).status_code == 200
        assert client.post("/api/telemetry", json=first).status_code == 409
        actual = client.post("/api/telemetry", json=second).json()
        assert actual["rul"] == pytest.approx(expected["rul"])
        assert client.post("/api/telemetry", json=first).status_code == 409
        assert client.post("/api/replay/start").status_code == 409
        assert client.get("/api/state").json()["events"] == 2
        assert "pi_events_total 2.0" in client.get("/metrics").text


def test_native_replay_only_consumes_held_out_units_and_resumes(registry, monkeypatch, tmp_path):
    import time
    from fastapi.testclient import TestClient
    from predictive_intelligence.api import app

    metadata = registry.metadata("first")
    metadata["split_unit_ids"] = {"train": [1], "test": [2]}
    atomic_json(tmp_path / "versions/first/metadata.json", metadata)
    registry.promote("first", "first")
    atomic_json(tmp_path / "manifest.json", {"source": metadata["source"]})
    (tmp_path / "train_FD001.txt").write_text("".join(
        f"{unit} {cycle}" + " 0" * 24 + "\n"
        for unit in (1, 2) for cycle in (1, 2, 3)
    ))
    monkeypatch.setenv("PI_AUTOREPLAY", "0")
    monkeypatch.setenv("PI_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PI_DATA", str(tmp_path))
    with TestClient(app) as client:
        for expected in [1, 2]:
            assert client.post("/api/replay/start?interval=0.001&limit=1").is_success
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                state = client.get("/api/state").json()
                if not state["running"]:
                    break
                time.sleep(.01)
            assert not state["running"] and not state["error"]
            assert state["events"] == expected
            assert [(u["unit_id"], u["cycle"]) for u in state["units"]] == [(2, expected)]
