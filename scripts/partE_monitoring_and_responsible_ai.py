"""Part E: latency monitoring, drift, fairness, privacy and human-oversight tables.
Writes reports/partE_serving_and_responsible_ai.md.
Run from the repository root:  PYTHONPATH=. python scripts/partE_monitoring_and_responsible_ai.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops import drift
from mlops.monitoring import LOG_PATH, MONITOR

SEED = 42
rng = np.random.default_rng(SEED)
out = []


def md_table(df, index=False, floatfmt=".4f"):
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join("-" if (isinstance(v, float) and np.isnan(v)) else
                                         (format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v))
                                         for v in row) + " |")
    return "\n".join(lines)


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "rider_load",
          "weather", "payment_mode", "promo_used"]

# =================== 4. Monitoring: 200 simulated requests ===================
if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)
from app.main import app                      # noqa: E402

pool = test.dropna(subset=FIELDS)
with TestClient(app) as client:
    for i in range(200):
        row = pool.iloc[int(rng.integers(len(pool)))]
        body = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in FIELDS}
        body["order_ts"] = str(row["order_ts"])[:16]
        client.post("/predict/eta" if i % 2 == 0 else "/predict/cancel-risk", json=body)
lat = MONITOR.latency_percentiles()
sample_lines = open(LOG_PATH).read().splitlines()[:20]
print(f"200 requests: P50 {lat[50]:.2f} ms, P95 {lat[95]:.2f} ms, P99 {lat[99]:.2f} ms; "
      f"counter {MONITOR.total_predictions}, errors {MONITOR.total_errors}, flagged share (last 100) {MONITOR.flagged_share_last_100():.2f}")
out += ["# Part E - Serving, MLOps, monitoring and responsible AI", "",
        "## 1-3. API, packaging and release gates", "",
        "`app/main.py` serves GET /, /health, /info and POST /predict/eta, /predict/cancel-risk, /support/ask with "
        "Pydantic validation; both saved pipelines start with `build_features`, so training and serving share one "
        "code path. `tests/api_checks.py`, the Docker evidence and a passing and a deliberately failing run of "
        "`mlops/pipeline_gates.py` are in `docs/verification_log.md`.",
        "- The minority-share gate uses 5%. " + 'We keep the limit at 5% because cancelled orders are naturally less common, so setting the limit too high would stop every new model from being released; we keep it adjustable so we can change it if needed in the future.', "",
        "## 4. Structured logging and metrics", "",
        "Every prediction writes one JSON line to logs/predictions.jsonl (timestamp, endpoint, model version, "
        "prediction, confidence, latency) and never the request body, personal data or keys. `mlops/monitoring.py` "
        "keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions that "
        "were flagged) and a latency distribution.", "",
        f"| metric | value |", "|---|---|", f"| requests sent | 200 |",
        f"| total predictions (counter) | {MONITOR.total_predictions} |", f"| errors (counter) | {MONITOR.total_errors} |",
        f"| flagged share of last 100 cancel-risk predictions (gauge) | {MONITOR.flagged_share_last_100():.2f} |",
        f"| P50 latency (ms) | {lat[50]:.2f} |", f"| P95 latency (ms) | {lat[95]:.2f} |", f"| P99 latency (ms) | {lat[99]:.2f} |", "",
        f'- P99 matters more than the average because the average hides the slow ones: if 99 customers get their orders in about 30 minutes and 1 customer waits 3 hours, the average still looks fine, but that customer is frustrated and may leave a 1-star review. When there are thousands of requests, 1% means a lot of people waiting longer, so for our API we watch the P99 ({lat[99]:.1f} ms in this run) and not just the average.', "",
        "Twenty sample log lines:", "", "```", *sample_lines, "```", ""]

# =================== 5. Drift ===================
d1 = drift.drift_table(train, test)
shifted, relabelled, target = drift.shifted_copy(test)
d2 = drift.drift_table(train, shifted)
print(f"Drift: reference missing weather {train.weather.isna().sum()}/{len(train)}, test {test.weather.isna().sum()}/{len(test)}; "
      f"relabelled {relabelled} rows so heavy_rain = {target}")
print("Shifted distance_km PSI:", round(float(d2.loc[d2.input == 'distance_km', 'PSI'].iloc[0]), 3))
out += ["## 5. Drift detection (reference = data/train.csv)", "",
        f"Missing weather is its own category ({train.weather.isna().sum()} of {len(train)} reference rows, "
        f"{test.weather.isna().sum()} of {len(test)} test rows). PSI uses 10 reference-quantile bins (duplicate edges "
        "dropped, 1e-4 added to empty bins); status: no drift (PSI < 0.1), monitor (0.1-0.2), significant drift (> 0.2).", "",
        "### (a) data/test.csv vs reference", "", md_table(d1), "",
        f"### (b) shifted test copy (distance_km + 4; {relabelled} rows relabelled heavy_rain so it is {target} of "
        f"{len(test)} rows = 25%)", "", md_table(d2), "",
        "- We should retrain the model whenever the data changes a lot (PSI of any model input goes above 0.2) or when its predictions become less accurate (for example, the ETA RMSE on recently delivered orders becomes more than 10% worse than our 5.58 minutes). Before using the new model, it must pass the release gates and we must check that it performs better than the old one on the same recent data, so we don't replace a good model with a worse one.", ""]

# =================== 6(i). Fairness ===================
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]
proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
pred = (proba >= thr).astype(int)
y = test["cancelled"].to_numpy()
f_rows = []
for city in sorted(test.city.unique()):
    m = (test.city == city).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y[m], pred[m], labels=[0, 1]).ravel()
    f_rows.append((city, int(m.sum()), int(y[m].sum()), pred[m].mean(), tp / max(1, tp + fn), fp / max(1, fp + tn),
                   tp / (tp + fp) if (tp + fp) else float("nan")))
fair = pd.DataFrame(f_rows, columns=["city", "orders", "actual cancellations", "selection rate", "true-positive rate",
                                     "false-positive rate", "precision"])
dpd = fair["selection rate"].max() - fair["selection rate"].min()
eod = fair["true-positive rate"].max() - fair["true-positive rate"].min()
ratio = fair["selection rate"].min() / fair["selection rate"].max()
print(f"Fairness: DPD {dpd:.4f}, EOD {eod:.4f}, selection ratio {ratio:.4f} ({'FLAG' if ratio < 0.8 else 'ok'})")
out += ["## 6. Responsible AI", "", f"### (i) Fairness by city (test set, threshold {thr})", "", md_table(fair), "",
        f"- Demographic parity difference (max - min selection rate): **{dpd:.4f}**",
        f"- Equal-opportunity difference (max - min true-positive rate): **{eod:.4f}**",
        f"- Selection ratio (lowest / highest selection rate): **{ratio:.4f}** -> "
        f"{'below 0.80, flagged' if ratio < 0.8 else 'not below 0.80'}", "",
        '- The results show that the model does not treat all cities equally: some cities get flagged more often than others (Delhi 12.7% vs Mumbai 17.5%, a selection ratio of 0.72, below the 0.80 line), and it catches more cancelled orders in some cities than others (66% in Hyderabad but only 46% in Pune). However, each city has only 25 to 41 actual cancellations, so even a difference of 2 or 3 orders can change the results quite a lot, and part of the gap may be chance. One way to improve this is to collect more data over the next few months and check again before changing the model. The downside is that it takes time, and if the model really is unfair, the problem may continue while we wait.', ""]

# =================== 6(ii). Privacy ===================
P = [
    ("orders.csv", "order_id", "quasi-identifier", "links to a single order; pseudonymise in logs"),
    ("orders.csv", "customer_id", "direct identifier", "identifies a customer; never log raw, pseudonymise if needed"),
    ("orders.csv", "restaurant_id", "quasi-identifier", "business identifier; can narrow down a person with time and city"),
    ("orders.csv", "order_ts", "quasi-identifier", "exact time can re-identify combined with city"),
    ("orders.csv", "city", "quasi-identifier", "location; coarse but combinable"),
    ("orders.csv", "items", "non-identifying", "order content count"),
    ("orders.csv", "order_value_inr", "non-identifying", "amount; sensitive only in combination"),
    ("orders.csv", "distance_km", "quasi-identifier", "with restaurant it hints at the home location"),
    ("orders.csv", "prep_time_min", "non-identifying", "kitchen metric"),
    ("orders.csv", "rider_load", "non-identifying", "operations metric"),
    ("orders.csv", "weather", "non-identifying", "environmental"),
    ("orders.csv", "payment_mode", "non-identifying", "category only, no card data"),
    ("orders.csv", "promo_used", "non-identifying", "flag"),
    ("orders.csv", "delivery_time_min", "non-identifying", "outcome metric"),
    ("orders.csv", "cancelled", "non-identifying", "outcome flag"),
    ("orders.csv", "refund_issued", "non-identifying", "outcome flag"),
    ("restaurants.csv", "restaurant_id", "quasi-identifier", "business identifier"),
    ("restaurants.csv", "cuisine", "non-identifying", "category"),
    ("restaurants.csv", "rating", "non-identifying", "aggregate score"),
    ("restaurants.csv", "avg_prep_min", "non-identifying", "aggregate metric"),
    ("restaurants.csv", "price_tier", "non-identifying", "category"),
    ("customers.csv", "customer_id", "direct identifier", "identifies a customer"),
    ("customers.csv", "city", "quasi-identifier", "location"),
    ("customers.csv", "monthly_orders", "quasi-identifier", "behaviour profile; combinable"),
    ("customers.csv", "avg_order_value_inr", "quasi-identifier", "behaviour profile; combinable"),
    ("customers.csv", "promo_share", "quasi-identifier", "behaviour profile; combinable"),
    ("customers.csv", "late_night_share", "quasi-identifier", "behaviour profile; reveals habits"),
    ("interactions.csv", "user_id", "direct identifier", "identifies a panel user"),
    ("interactions.csv", "restaurant_id", "quasi-identifier", "business identifier"),
    ("interactions.csv", "rating", "non-identifying", "opinion score"),
    ("tickets.csv", "ticket_id", "quasi-identifier", "links to one support case"),
    ("tickets.csv", "text", "quasi-identifier", "free text may contain names, phones or addresses; mask before logging"),
    ("tickets.csv", "category", "non-identifying", "label"),
    ("anomaly_truth.csv", "order_id", "quasi-identifier", "links to a single order"),
    ("help_center.json", "doc_id", "non-identifying", "policy identifier"),
    ("help_center.json", "text", "non-identifying", "public policy text"),
    ("golden_set.json", "question", "non-identifying", "synthetic question"),
    ("golden_set.json", "expected_doc_id", "non-identifying", "policy identifier"),
]
priv = pd.DataFrame(P, columns=["file", "column / key", "class", "reason"])
out += ["### (ii) Privacy: every column of every generated data file", "", md_table(priv), "",
        "Prediction logs store no identifiers at all (only endpoint, model version, prediction, confidence and "
        "latency); if an order had to be traced, its order_id would be stored pseudonymised (a keyed hash).",
        "- Pseudonymisation is when the real ID of a customer is replaced with a secret code that only the holder of the secret key (here, the company) can turn back into the real ID, so it is still personal data under the law. Anonymisation is when the ID and any other identifying details are removed or blurred so much that nobody, not even the company, can find out who the person is, even by combining it with other data; this is better for customer privacy, but the company can no longer link one customer's orders together.", ""]

# =================== 6(iv). Human oversight bands ===================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
X_tr, y_tr = train.drop(columns=["cancelled"]), train["cancelled"]
oof = cross_val_predict(clone(cancel_pipe), X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
ths = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_threshold(cost_fp, cost_fn=120):
    costs = [((cost_fn * ((oof < t) & (y_tr == 1)).sum()) + cost_fp * ((oof >= t) & (y_tr == 0)).sum()) / len(y_tr)
             for t in ths]
    return float(ths[int(np.argmin(costs))])


MSG_COST, CALL_COST, MISS_COST = 2, 15, 120
low = best_threshold(MSG_COST)            # cheapest threshold if a flag only costs an automated message
high = thr                                # Stage 2 threshold with a human call (INR 15)
low = min(low, high - 0.01)
bands = [("low", f"p < {low:.2f}", "no action", proba < low),
         ("medium", f"{low:.2f} <= p < {high:.2f}", "proactive confirmation message (about INR 2)", (proba >= low) & (proba < high)),
         ("high", f"p >= {high:.2f}", "human support call (INR 15)", proba >= high)]
b_rows = []
for name, rng_txt, action, m in bands:
    per1000 = m.mean() * 1000
    act_cost = {"low": 0, "medium": MSG_COST, "high": CALL_COST}[name] * per1000
    missed = (m & (y == 1)).mean() * 1000 if name == "low" else 0.0
    b_rows.append((name, rng_txt, action, per1000, (m & (y == 1)).sum() / max(1, m.sum()), act_cost, missed * MISS_COST))
band_df = pd.DataFrame(b_rows, columns=["band", "predicted risk", "action", "orders per 1,000", "cancel rate in band",
                                        "action cost INR per 1,000", "missed-cancellation cost INR per 1,000"])
print(f"Oversight bands: low < {low:.2f}, high >= {high:.2f}; orders per 1,000 = {band_df['orders per 1,000'].round(1).tolist()}")
out += ["### (iv) Human oversight policy", "",
        f"Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: {high:.2f} is the "
        f"cost-optimal threshold when a flag costs a human call (INR {CALL_COST}); {low:.2f} is the cost-optimal "
        f"threshold when a flag only costs an automated message (assumed INR {MSG_COST}). Volumes are expected numbers "
        "per 1,000 orders on the test set.", "", md_table(band_df, floatfmt=".2f"), "",
        "### (iii) Documentation", "",
        "`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (decision records and a "
        "short risk register).", ""]

with open("reports/partE_serving_and_responsible_ai.md", "w") as f:
    f.write("\n".join(out))
print("Wrote reports/partE_serving_and_responsible_ai.md")
