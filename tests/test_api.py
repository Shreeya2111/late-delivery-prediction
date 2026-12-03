# API tests. they use the committed model and snapshot, so they also run on GitHub without the raw data
import copy
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "api"))
sys.path.append(str(ROOT / "src"))
import app as api  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setenv("PREDICTION_LOG", str(tmp_path_factory.mktemp("logs") / "predictions.jsonl"))
    with TestClient(api.app) as c:
        yield c
    patch.undo()


@pytest.fixture
def order(client):
    # ids taken from the snapshot itself
    snap = api.app.state.snapshot
    return {
        "purchase_timestamp": "2018-06-12 14:30:00",
        "estimated_delivery_date": "2018-07-02",
        "customer_zip_code_prefix": "20021",
        "customer_state": "RJ",
        "items": [{"product_id": snap["products"].index[0], "seller_id": snap["sellers"].index[0],
                   "price": 69.9, "freight_value": 13.08}],
    }


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_version"].startswith("v1-lr-")


def test_valid_order(client, order):
    r = client.post("/predict", json=order)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["late_probability"] <= 1
    assert body["flag_high_risk"] == (body["late_probability"] >= body["threshold"])
    assert body["model_version"] == client.get("/health").json()["model_version"]
    assert body["warnings"] == []


def change(order, path, value):
    # copy of the order with one field changed. path like ("items", 0, "price"), value None removes it
    new = copy.deepcopy(order)
    target = new
    for key in path[:-1]:
        target = target[key]
    if value is None:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return new


BAD = {
    "missing field": (("customer_state",), None, "customer_state"),
    "negative price": (("items", 0, "price"), -5, "items.0.price"),
    "price as text": (("items", 0, "price"), "cheap", "items.0.price"),
    "no items": (("items",), [], "items"),
    "unknown seller": (("items", 0, "seller_id"), "nobody", "items.0.seller_id"),
    "bad state": (("customer_state",), "XX", "customer_state"),
    "bad zip": (("customer_zip_code_prefix",), "12", "customer_zip_code_prefix"),
    "misspelled field": (("custmer_state",), "RJ", "custmer_state"),
    "older than snapshot": (("purchase_timestamp",), "2018-01-01 10:00:00", "purchase_timestamp"),
    "promise before purchase": (("estimated_delivery_date",), "2018-06-01", "body"),
}


@pytest.mark.parametrize("path,value,field", BAD.values(), ids=BAD.keys())
def test_bad_input_gives_422(client, order, path, value, field):
    r = client.post("/predict", json=change(order, path, value))
    assert r.status_code == 422
    assert field in [e["field"] for e in r.json()["detail"]]


def test_nan_and_broken_json(client, order):
    text = json.dumps(order).replace("69.9", "NaN")
    for body in [text, "this is not json"]:
        r = client.post("/predict", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 422


def test_unknown_product_is_scored_with_warning(client, order):
    r = client.post("/predict", json=change(order, ("items", 0, "product_id"), "new product"))
    assert r.status_code == 200
    assert len(r.json()["warnings"]) == 1


def test_prediction_is_logged(client, order, tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    r = client.post("/predict", json=dict(order, order_id="my-order-1"))
    client.post("/predict", json=change(order, ("items",), []))  # rejected requests are not logged
    lines = log.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["order_id"] == "my-order-1"
    assert record["request_id"] == r.json()["request_id"]
    assert record["late_probability"] == r.json()["late_probability"]
    assert record["logged_at"] and record["model_version"] and record["promised_days"] == 20


def test_model_is_loaded_once(order, monkeypatch, tmp_path):
    calls = []
    real = api.load_model
    monkeypatch.setattr(api, "load_model", lambda: calls.append(1) or real())
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "p.jsonl"))
    with TestClient(api.app) as c:
        snap = api.app.state.snapshot
        order = change(order, ("items", 0, "seller_id"), snap["sellers"].index[0])
        for _ in range(3):
            assert c.post("/predict", json=order).status_code == 200
    assert len(calls) == 1
