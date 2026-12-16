# Part E - Serving, MLOps, monitoring and responsible AI

## 1-3. API, packaging and release gates

`app/main.py` serves GET /, /health, /info and POST /predict/eta, /predict/cancel-risk, /support/ask with Pydantic validation; both saved pipelines start with `build_features`, so training and serving share one code path. `tests/api_checks.py`, the Docker evidence and a passing and a deliberately failing run of `mlops/pipeline_gates.py` are in `docs/verification_log.md`.
- The minority-share gate uses 5%: WRITE IN YOUR OWN WORDS one sentence on why this threshold is configurable and relaxed for a naturally rare event.

## 4. Structured logging and metrics

Every prediction writes one JSON line to logs/predictions.jsonl (timestamp, endpoint, model version, prediction, confidence, latency) and never the request body, personal data or keys. `mlops/monitoring.py` keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and a latency distribution.

| metric | value |
|---|---|
| requests sent | 200 |
| total predictions (counter) | 200 |
| errors (counter) | 0 |
| flagged share of last 100 cancel-risk predictions (gauge) | 0.18 |
| P50 latency (ms) | 13.25 |
| P95 latency (ms) | 17.76 |
| P99 latency (ms) | 20.17 |

- WRITE IN YOUR OWN WORDS: one sentence on why P99 matters more than the average.

Twenty sample log lines:

```
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 49.89, "confidence": null, "latency_ms": 19.676}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.3006, "latency_ms": 14.715}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 50.901, "confidence": null, "latency_ms": 13.333}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.4636, "latency_ms": 13.119}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 36.314, "confidence": null, "latency_ms": 13.647}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.4356, "latency_ms": 13.0}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 48.081, "confidence": null, "latency_ms": 12.79}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.4144, "latency_ms": 13.537}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 69.946, "confidence": null, "latency_ms": 17.919}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 1, "confidence": 0.6503, "latency_ms": 13.384}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 40.413, "confidence": null, "latency_ms": 12.887}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 1, "confidence": 0.8094, "latency_ms": 13.308}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 54.421, "confidence": null, "latency_ms": 13.023}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.4714, "latency_ms": 13.919}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 27.428, "confidence": null, "latency_ms": 13.405}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.5361, "latency_ms": 12.935}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 62.235, "confidence": null, "latency_ms": 13.533}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 0, "confidence": 0.2101, "latency_ms": 14.009}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/eta", "model_version": "6a9f3150e8c2", "prediction": 69.633, "confidence": null, "latency_ms": 12.428}
{"timestamp": "2026-12-16T15:28:48", "endpoint": "/predict/cancel-risk", "model_version": "11868bf2a942", "prediction": 1, "confidence": 0.6253, "latency_ms": 13.331}
```

## 5. Drift detection (reference = data/train.csv)

Missing weather is its own category (193 of 9568 reference rows, 46 of 2392 test rows). PSI uses 10 reference-quantile bins (duplicate edges dropped, 1e-4 added to empty bins); status: no drift (PSI < 0.1), monitor (0.1-0.2), significant drift (> 0.2).

### (a) data/test.csv vs reference

| input | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | 4 | - | - | 0.0007 | no drift |

### (b) shifted test copy (distance_km + 4; 414 rows relabelled heavy_rain so it is 598 of 2392 rows = 25%)

| input | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | 4 | - | - | 0.2326 | significant drift |

- WRITE IN YOUR OWN WORDS (two sentences): the retraining rule your team would follow.

## 6. Responsible AI

### (i) Fairness by city (test set, threshold 0.61)

| city | orders | actual cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1660 | 0.4848 | 0.1443 | 0.1860 |
| Delhi | 450 | 25 | 0.1267 | 0.6000 | 0.0988 | 0.2632 |
| Hyderabad | 426 | 29 | 0.1573 | 0.6552 | 0.1209 | 0.2836 |
| Mumbai | 525 | 29 | 0.1752 | 0.6207 | 0.1492 | 0.1957 |
| Pune | 473 | 41 | 0.1543 | 0.4634 | 0.1250 | 0.2603 |

- Demographic parity difference (max - min selection rate): **0.0486**
- Equal-opportunity difference (max - min true-positive rate): **0.1918**
- Selection ratio (lowest / highest selection rate): **0.7228** -> below 0.80, flagged

- WRITE IN YOUR OWN WORDS: an honest interpretation (note the small number of positives per city), one mitigation and its trade-off.

### (ii) Privacy: every column of every generated data file

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv | order_id | quasi-identifier | links to a single order; pseudonymise in logs |
| orders.csv | customer_id | direct identifier | identifies a customer; never log raw, pseudonymise if needed |
| orders.csv | restaurant_id | quasi-identifier | business identifier; can narrow down a person with time and city |
| orders.csv | order_ts | quasi-identifier | exact time can re-identify combined with city |
| orders.csv | city | quasi-identifier | location; coarse but combinable |
| orders.csv | items | non-identifying | order content count |
| orders.csv | order_value_inr | non-identifying | amount; sensitive only in combination |
| orders.csv | distance_km | quasi-identifier | with restaurant it hints at the home location |
| orders.csv | prep_time_min | non-identifying | kitchen metric |
| orders.csv | rider_load | non-identifying | operations metric |
| orders.csv | weather | non-identifying | environmental |
| orders.csv | payment_mode | non-identifying | category only, no card data |
| orders.csv | promo_used | non-identifying | flag |
| orders.csv | delivery_time_min | non-identifying | outcome metric |
| orders.csv | cancelled | non-identifying | outcome flag |
| orders.csv | refund_issued | non-identifying | outcome flag |
| restaurants.csv | restaurant_id | quasi-identifier | business identifier |
| restaurants.csv | cuisine | non-identifying | category |
| restaurants.csv | rating | non-identifying | aggregate score |
| restaurants.csv | avg_prep_min | non-identifying | aggregate metric |
| restaurants.csv | price_tier | non-identifying | category |
| customers.csv | customer_id | direct identifier | identifies a customer |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders | quasi-identifier | behaviour profile; combinable |
| customers.csv | avg_order_value_inr | quasi-identifier | behaviour profile; combinable |
| customers.csv | promo_share | quasi-identifier | behaviour profile; combinable |
| customers.csv | late_night_share | quasi-identifier | behaviour profile; reveals habits |
| interactions.csv | user_id | direct identifier | identifies a panel user |
| interactions.csv | restaurant_id | quasi-identifier | business identifier |
| interactions.csv | rating | non-identifying | opinion score |
| tickets.csv | ticket_id | quasi-identifier | links to one support case |
| tickets.csv | text | quasi-identifier | free text may contain names, phones or addresses; mask before logging |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | quasi-identifier | links to a single order |
| help_center.json | doc_id | non-identifying | policy identifier |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic question |
| golden_set.json | expected_doc_id | non-identifying | policy identifier |

Prediction logs store no identifiers at all (only endpoint, model version, prediction, confidence and latency); if an order had to be traced, its order_id would be stored pseudonymised (a keyed hash).
- WRITE IN YOUR OWN WORDS: define pseudonymisation and anonymisation in one sentence each.

### (iv) Human oversight policy

Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: 0.61 is the cost-optimal threshold when a flag costs a human call (INR 15); 0.09 is the cost-optimal threshold when a flag only costs an automated message (assumed INR 2). Volumes are expected numbers per 1,000 orders on the test set.

| band | predicted risk | action | orders per 1,000 | cancel rate in band | action cost INR per 1,000 | missed-cancellation cost INR per 1,000 |
|---|---|---|---|---|---|---|
| low | p < 0.09 | no action | 135.45 | 0.02 | 0.00 | 301.00 |
| medium | 0.09 <= p < 0.61 | proactive confirmation message (about INR 2) | 707.78 | 0.04 | 1415.55 | 0.00 |
| high | p >= 0.61 | human support call (INR 15) | 156.77 | 0.23 | 2351.59 | 0.00 |

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (decision records and a short risk register).
