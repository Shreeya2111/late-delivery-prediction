# small REST API around the v1 logistic regression (same model as src/predict.py).
# history features come from the snapshot in models/snapshot/ (see src/snapshot.py), not from data/raw/:
# a service would read precomputed features from a store that is refreshed now and then.
# run:  uvicorn app:app --app-dir api
import hashlib
import json
import logging
import os
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from helpers import ROOT  # noqa: E402
from predict import load_model, score_features  # noqa: E402
from snapshot import load_snapshot, features_from_snapshot  # noqa: E402

STATES = Literal["AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
                 "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO"]

log_lock = threading.Lock()


def log_path():
    return Path(os.environ.get("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(min_length=1, max_length=64)
    seller_id: str = Field(min_length=1, max_length=64)
    price: float = Field(gt=0, allow_inf_nan=False)
    freight_value: float = Field(ge=0, allow_inf_nan=False)


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field should be an error, not ignored

    order_id: str | None = Field(default=None, max_length=64)  # optional, to join with the outcome later
    purchase_timestamp: datetime
    estimated_delivery_date: date
    customer_zip_code_prefix: str = Field(pattern=r"^\d{5}$")
    customer_state: STATES
    items: Annotated[list[Item], Field(min_length=1, max_length=100)]

    @field_validator("purchase_timestamp")
    @classmethod
    def no_timezone(cls, v):
        if v.tzinfo is not None:
            raise ValueError("give local time without a timezone, like 2018-06-12 14:30:00")
        return v

    @model_validator(mode="after")
    def promise_after_purchase(self):
        if self.estimated_delivery_date < self.purchase_timestamp.date():
            raise ValueError("estimated_delivery_date is before the purchase date")
        return self


@asynccontextmanager
async def lifespan(app):
    # loaded once when the server starts, every request reuses them
    app.state.model, app.state.info = load_model()
    app.state.snapshot = load_snapshot()
    digest = hashlib.sha256((ROOT / "models" / "lr.joblib").read_bytes()).hexdigest()
    app.state.version = "v1-lr-" + digest[:8]
    yield


app = FastAPI(title="Late delivery risk", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_input(request: Request, exc: RequestValidationError):
    # short messages, one per problem. the input is not echoed back (NaN cannot be written as json)
    errors = []
    for e in exc.errors():
        field = ".".join(str(p) for p in e["loc"][1:])
        if e["type"] == "json_invalid" or not field:
            field = "body"
        errors.append({"field": field, "message": e["msg"].removeprefix("Value error, ")})
    return JSONResponse(status_code=422, content={"detail": errors})


def reject(field, message):
    raise HTTPException(status_code=422, detail=[{"field": field, "message": message}])


@app.get("/health")
def health(request: Request):
    s = request.app.state
    return {"status": "ok", "model_version": s.version, "snapshot_date": str(s.snapshot["date"].date())}


@app.post("/predict")
def predict(order: Order, request: Request):
    s = request.app.state
    snap = s.snapshot
    purchase = order.purchase_timestamp

    # the snapshot holds everything up to its date, for an older order that would be future information
    if purchase < snap["date"]:
        reject("purchase_timestamp", f"is before the history snapshot ({snap['date'].date()})")
    for i, item in enumerate(order.items):
        if item.seller_id not in snap["sellers"].index:
            reject(f"items.{i}.seller_id", "unknown seller")

    # unknown products and zips can still be scored, the model fills in missing values
    warnings = []
    if any(item.product_id not in snap["products"].index for item in order.items):
        warnings.append("unknown product_id, category and size treated as missing")
    if order.customer_zip_code_prefix not in snap["zip_geo"].index:
        warnings.append("unknown customer zip, distance treated as missing")

    raw = order.model_dump()
    feats = features_from_snapshot(raw, snap)
    result = score_features(feats, s.model, s.info)

    response = {
        "request_id": str(uuid.uuid4()),
        "order_id": order.order_id,
        "late_probability": result["late_probability"],
        "flag_high_risk": bool(result["flag_high_risk"]),
        "threshold": result["threshold"],
        "model_version": s.version,
        "snapshot_date": str(snap["date"].date()),
        "warnings": warnings,
    }
    try:
        log_prediction(order, feats.iloc[0], response)
    except OSError as e:  # a full or read-only disk should not stop predictions
        logging.getLogger("uvicorn.error").warning("could not write the prediction log: %s", type(e).__name__)
    return response


def log_prediction(order, feats, response):
    # one json line per prediction. later these can be joined with real delivery dates (feedback loop)
    record = {
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{k: response[k] for k in ["request_id", "order_id", "model_version", "snapshot_date",
                                    "late_probability", "flag_high_risk"]},
        "purchase_timestamp": str(order.purchase_timestamp),
        "estimated_delivery_date": str(order.estimated_delivery_date),
        "customer_state": order.customer_state,
        "seller_state": feats["seller_state"],
        "n_items": int(feats["n_items"]),
        "total_price": round(float(feats["total_price"]), 2),
        "promised_days": int(feats["promised_days"]),
        "distance_km": None if feats["distance_km"] != feats["distance_km"] else round(float(feats["distance_km"]), 1),
        "freight_ratio": round(float(feats["freight_ratio"]), 4),
    }
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with log_lock, open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
