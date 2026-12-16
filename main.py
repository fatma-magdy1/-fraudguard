"""
Fraud Detection API
--------------------
Serves the pre-trained CatBoost model exactly as it was trained:
no retraining, no changes to the model.

Flow: receive one transaction -> build the 19 features in metadata order ->
predict_proba -> compare with the metadata threshold -> return Fraud/Normal.

Also exposes the model's own measured numbers (/metrics) so the dashboard
shows real values instead of typed-in ones.
"""

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "Final_CatBoost_Behavioral.cbm"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", MODELS_DIR / "model_metadata.json"))
# Measured scores of the trained model (confusion matrices, precision, recall, AUC...).
EVALUATION_PATH = Path(os.getenv("EVALUATION_PATH", MODELS_DIR / "evaluation_results.json"))
# Analyst decisions are kept here so they survive a page refresh.
DECISIONS_PATH = Path(os.getenv("DECISIONS_PATH", BASE_DIR / "decisions.json"))

# 1) Metadata: feature order, categorical features, decision threshold.
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
FEATURES = metadata["features"]
CAT_FEATURES = metadata["categorical_features"]
THRESHOLD = float(metadata["threshold"])

app = FastAPI(title="Fraud Detection API", version="1.0.0")

# Let a page running in the browser (HTML/JS) call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2) Load the trained model once, when the service starts.
model = CatBoostClassifier()
model.load_model(str(MODEL_PATH))


class Transaction(BaseModel):
    """One transaction, with the 19 features the model was trained on."""

    amt: float
    # category must be one of the values the model saw during training, as a string.
    category: str
    trans_hour: int = Field(ge=0, le=23)
    trans_day: int
    trans_month: int = Field(ge=1, le=12)
    # Monday = 0 ... Sunday = 6
    trans_dayofweek: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    customer_age: int
    merchant_distance_km: float
    card_txn_count_prev: int = Field(ge=0)
    # For a card with no history: send null for the next four fields,
    # and 0 for the counts, sums and has_card_history.
    card_avg_amt_prev: Optional[float] = None
    card_max_amt_prev: Optional[float] = None
    time_since_last_txn_min: Optional[float] = None
    amt_to_card_avg_ratio: Optional[float] = None
    txn_count_prev_1h: int = Field(ge=0)
    txn_count_prev_24h: int = Field(ge=0)
    amount_sum_prev_1h: float = Field(ge=0)
    amount_sum_prev_24h: float = Field(ge=0)
    has_card_history: int = Field(ge=0, le=1)


def _to_number(value: Optional[float]) -> float:
    """JSON null means 'no history' and the model expects NaN for it."""
    return math.nan if value is None else float(value)


class Decision(BaseModel):
    """One analyst decision about one transaction."""

    transaction_id: str
    decision: Literal["Approved", "Flagged", "Blocked"]
    reason: Optional[str] = None


def _read_decisions() -> dict:
    if DECISIONS_PATH.exists():
        return json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    return {}


@app.get("/decisions")
def list_decisions() -> dict:
    """Every decision saved so far, keyed by transaction id."""
    return _read_decisions()


@app.post("/decisions")
def save_decision(decision: Decision) -> dict:
    """Store an analyst decision. The model is not touched."""
    data = _read_decisions()
    data[decision.transaction_id] = {
        "decision": decision.decision,
        "reason": decision.reason,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    DECISIONS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"saved": True, "transaction_id": decision.transaction_id,
            "decision": decision.decision}


def _split_metrics(split: dict) -> dict:
    """Turn one split of evaluation_results.json into readable numbers."""
    # sklearn confusion_matrix order: [[TN, FP], [FN, TP]]
    tn, fp = int(split["confusion_matrix"][0][0]), int(split["confusion_matrix"][0][1])
    fn, tp = int(split["confusion_matrix"][1][0]), int(split["confusion_matrix"][1][1])
    report = split["classification_report"]
    normal = tn + fp
    fraud = fn + tp
    rows = normal + fraud
    return {
        "rows": rows,
        "normal": normal,
        "fraud": fraud,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "roc_auc": split["roc_auc"],
        "average_precision": split["average_precision"],
        "accuracy": report["accuracy"],
        # How often a normal transaction raises an alert, and the analyst load.
        "false_alarm_rate": (fp / normal) if normal else 0.0,
        "fraud_rate": (fraud / rows) if rows else 0.0,
        "alerts_per_1000": ((tp + fp) / rows * 1000) if rows else 0.0,
    }


@app.get("/metrics")
def metrics() -> dict:
    """The model's measured quality, read from its own evaluation file."""
    if not EVALUATION_PATH.exists():
        return {"available": False, "path": str(EVALUATION_PATH),
                "error": "evaluation_results.json was not found next to the model."}
    raw = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    return {
        "available": True,
        "source": EVALUATION_PATH.name,
        "model_name": metadata["model_name"],
        "threshold": THRESHOLD,
        "threshold_source": metadata.get("threshold_source"),
        "number_of_features": metadata["number_of_features"],
        "categorical_features": CAT_FEATURES,
        "training_rows": metadata.get("training_rows"),
        "catboost_version": metadata.get("catboost_version"),
        "training_parameters": metadata.get("training_parameters"),
        "dataset": metadata.get("dataset"),
        "score_note": metadata.get("score_note"),
        "test": _split_metrics(raw["test"]),
        "validation": _split_metrics(raw["validation"]),
    }


# --- the pages, served by this same service so everything runs from one URL ---
@app.get("/", include_in_schema=False)
def home():
    """Open the dashboard: http://127.0.0.1:8010/"""
    page = BASE_DIR / "dashboard.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="dashboard.html was not found next to main.py")
    return FileResponse(page)


@app.get("/dashboard.html", include_in_schema=False)
def dashboard_page():
    return home()


@app.get("/index.html", include_in_schema=False)
def live_check_page():
    """The single-transaction check page."""
    page = BASE_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="index.html was not found next to main.py")
    return FileResponse(page)


@app.get("/data.js", include_in_schema=False)
def data_js():
    """Optional: transactions built by make_features.py from a CSV."""
    page = BASE_DIR / "data.js"
    if not page.exists():
        raise HTTPException(status_code=404, detail="data.js was not found next to main.py")
    return FileResponse(page)


@app.get("/health")
def health() -> dict:
    """Check that the service and the model are loaded."""
    return {"status": "ok", "model": metadata["model_name"], "threshold": THRESHOLD}


@app.post("/predict")
def predict(transaction: Transaction) -> dict:
    """Receive one transaction and return Fraud or Normal with the fraud score."""
    data = transaction.model_dump()

    # 3) One row, columns in the exact order the model was trained on.
    row = pd.DataFrame(
        [[_to_number(data[name]) if name not in CAT_FEATURES else str(data[name]) for name in FEATURES]],
        columns=FEATURES,
    )

    # 4) Fraud score = probability of class 1. The model itself is untouched.
    fraud_score = float(model.predict_proba(row)[0][1])

    # 5) Compare with the threshold from the metadata.
    prediction = "Fraud" if fraud_score >= THRESHOLD else "Normal"

    return {
        "prediction": prediction,
        "fraud_score": round(fraud_score, 4),
        "threshold": THRESHOLD,
    }
