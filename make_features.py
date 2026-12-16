"""
Build the 19 model features from a Sparkov-style transactions CSV.

The behavioral features are computed strictly from transactions that happened
BEFORE the current one (same card), exactly as model_metadata.json requires.

Usage:
    python make_features.py fraudTest.csv 200
It writes data.js, which dashboard.html picks up automatically.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "amt", "category", "trans_hour", "trans_day", "trans_month", "trans_dayofweek",
    "is_weekend", "customer_age", "merchant_distance_km", "card_txn_count_prev",
    "card_avg_amt_prev", "card_max_amt_prev", "time_since_last_txn_min",
    "amt_to_card_avg_ratio", "txn_count_prev_1h", "txn_count_prev_24h",
    "amount_sum_prev_1h", "amount_sum_prev_24h", "has_card_history",
]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df = df.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)

    df["trans_hour"] = df["trans_date_trans_time"].dt.hour
    df["trans_day"] = df["trans_date_trans_time"].dt.day
    df["trans_month"] = df["trans_date_trans_time"].dt.month
    df["trans_dayofweek"] = df["trans_date_trans_time"].dt.dayofweek      # Monday = 0
    df["is_weekend"] = df["trans_dayofweek"].isin([5, 6]).astype(int)
    df["customer_age"] = ((df["trans_date_trans_time"] - df["dob"]).dt.days // 365).astype(int)
    df["merchant_distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    by_card = df.groupby("cc_num")
    # Everything below uses only rows before the current one (shift(1)).
    df["card_txn_count_prev"] = by_card.cumcount()
    df["card_avg_amt_prev"] = by_card["amt"].transform(lambda s: s.shift().expanding().mean())
    df["card_max_amt_prev"] = by_card["amt"].transform(lambda s: s.shift().expanding().max())
    prev_time = by_card["trans_date_trans_time"].shift()
    df["time_since_last_txn_min"] = (
        (df["trans_date_trans_time"] - prev_time).dt.total_seconds() / 60.0
    )
    df["amt_to_card_avg_ratio"] = df["amt"] / df["card_avg_amt_prev"]
    df["has_card_history"] = (df["card_txn_count_prev"] > 0).astype(int)

    # Rolling counts and sums inside 1h and 24h windows, current row excluded.
    ones = pd.Series(1, index=df.index)
    counts_1h, counts_24h, sums_1h, sums_24h = [], [], [], []
    for card, part in df.groupby("cc_num", sort=False):
        idx = part.index
        t = part["trans_date_trans_time"]
        c1 = pd.Series(0, index=idx, dtype=int)
        c24 = pd.Series(0, index=idx, dtype=int)
        s1 = pd.Series(0.0, index=idx)
        s24 = pd.Series(0.0, index=idx)
        times = t.values
        amounts = part["amt"].values
        for i in range(len(idx)):
            window_1h = 0
            window_24h = 0
            amount_1h = 0.0
            amount_24h = 0.0
            for j in range(i - 1, -1, -1):
                delta_min = (times[i] - times[j]) / np.timedelta64(1, "m")
                if delta_min > 24 * 60:
                    break
                window_24h += 1
                amount_24h += amounts[j]
                if delta_min <= 60:
                    window_1h += 1
                    amount_1h += amounts[j]
            c1.iloc[i] = window_1h
            c24.iloc[i] = window_24h
            s1.iloc[i] = amount_1h
            s24.iloc[i] = amount_24h
        counts_1h.append(c1); counts_24h.append(c24); sums_1h.append(s1); sums_24h.append(s24)

    df["txn_count_prev_1h"] = pd.concat(counts_1h).sort_index()
    df["txn_count_prev_24h"] = pd.concat(counts_24h).sort_index()
    df["amount_sum_prev_1h"] = pd.concat(sums_1h).sort_index()
    df["amount_sum_prev_24h"] = pd.concat(sums_24h).sort_index()

    # No history means null for these four, as the model README says.
    for col in ["card_avg_amt_prev", "card_max_amt_prev",
                "time_since_last_txn_min", "amt_to_card_avg_ratio"]:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).astype(object).where(df[col].notna(), None)
    return df


def to_row(r, i):
    features = {}
    for f in FEATURES:
        v = r[f]
        if f == "category":
            features[f] = str(v)
        elif v is None or (isinstance(v, float) and np.isnan(v)):
            features[f] = None
        else:
            features[f] = float(v) if f in ("amt", "merchant_distance_km", "card_avg_amt_prev",
                                            "card_max_amt_prev", "time_since_last_txn_min",
                                            "amt_to_card_avg_ratio", "amount_sum_prev_1h",
                                            "amount_sum_prev_24h") else int(v)
    return {
        "id": "TXN-%05d" % (20000 + i),
        "merchant": str(r["category"]).replace("_", " ").title(),
        "customer": "card_%04d" % (abs(int(r["cc_num"])) % 10000),
        "country": "EG",
        "features": features,
    }


def main():
    csv_path = Path(sys.argv[1] if len(sys.argv) > 1 else "fraudTest.csv")
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    df = pd.read_csv(csv_path)
    print("rows read:", len(df))
    built = build(df)

    # Keep a mix: the most recent rows, plus the fraud rows, so the dashboard has both.
    built = built.dropna(subset=["amt"])
    fraud = built[built["is_fraud"] == 1].tail(limit // 4) if "is_fraud" in built else built.head(0)
    normal = built[built.get("is_fraud", 0) == 0].tail(limit - len(fraud)) if "is_fraud" in built else built.tail(limit)
    sample = pd.concat([fraud, normal]).sort_values("trans_date_trans_time")

    rows = [to_row(r, i) for i, (_, r) in enumerate(sample.iterrows())]
    out = Path("data.js")
    out.write_text(
        "// Generated by make_features.py from " + csv_path.name + "\n"
        "window.TXNS_EXTRA = " + json.dumps(rows, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    print("wrote", out, "with", len(rows), "transactions")


if __name__ == "__main__":
    main()
