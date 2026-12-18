# Zomato Order Intelligence Platform

Capstone project: delivery-time prediction, cancellation risk, customer intelligence,
a support assistant and a served API, built on synthetic data.

## Data

Create the data from the repository root:

    python data/generate_data.py

Expected output: 12,400 order rows (12,000 unique, 400 duplicates), cancel rate 0.0653,
240 restaurants, 1,800 customers, 19,694 interactions, 600 tickets, 18 docs, 16 golden questions.

### Data dictionary: orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time as text, in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | Customer city; inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items in the order |
| order_value_inr | Basket value in Indian Rupees; some rows stored as text like "INR 1,240" |
| distance_km | Restaurant-to-customer distance in km |
| prep_time_min | Kitchen preparation time in minutes |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | 1 if a promo code was used, else 0 |
| delivery_time_min | Delivery time in minutes; target of Part B Stage 1 (ETA) |
| cancelled | 1 if cancelled, else 0; target of Part B Stage 2 (cancellation risk) |
| refund_issued | 1 if a refund was issued; recorded after the order outcome (leaky) |

### Other files

- **restaurants.csv**: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- **customers.csv**: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behaviour segments; used in Part C).
- **interactions.csv**: user_id, restaurant_id, rating (1 to 5). A separate rating panel; user_id is not customers.csv's customer_id.
- **tickets.csv**: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- **help_center.json**: 18 policy documents (doc_id, text).
- **golden_set.json**: 16 questions, each with the expected_doc_id that answers it.
- **anomaly_truth.csv**: order_id of the 120 orders with an injected abnormal basket; used only to score anomaly detectors in Part C.

## Environment

Built and run in Google Colab (Python 3.12). Exact package versions are pinned in requirements.txt. Parts A to C and E ran on CPU; Part D ran on a free Colab T4 GPU only to make Qwen faster (the code also runs on CPU, just slower). Language model: Qwen/Qwen2.5-0.5B-Instruct; embedding model: sentence-transformers/all-MiniLM-L6-v2; cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2; level-2 security check: Qwen/Qwen2.5-1.5B-Instruct (the 0.5B model flagged every benign message, so the bigger model of the same family is used only for this check).

## How to reproduce (run from the repository root)

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | orders.csv rows: 12400, unique 12000, duplicates 400; cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | Cleaned row count: 11960; train 9568 / test 2392 |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | FINAL test RMSE 5.578 (62.2% below baseline 14.750); Lasso chosen |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | XGBoost chosen (CV PR-AUC 0.260, near-tie); cost threshold 0.61; test cost 5317.7 vs 5562.3 INR per 1,000 at 0.5 |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | MLP 4,545 parameters; test PR-AUC 0.256 vs XGBoost 0.316; XGBoost recommended |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | K = 3 segments; z-score F1 1.000; item-based RMSE 1.006 vs global 1.175 |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | Chroma collection help_center built with 18 documents (all-MiniLM-L6-v2, 384 dimensions) |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | Triage accuracy 0.53 zero-shot vs 0.84 few-shot; rerank best (MRR 0.863); threshold 0.30 |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | ALL API CHECKS PASSED (API = offline predictions, 422 on items=0, injection refused) |
| 10 | `PYTHONPATH=. python mlops/pipeline_gates.py` | data gate: PASS, model gate: PASS, output gate: PASS |
| 11 | `PYTHONPATH=. python scripts/partE_monitoring_and_responsible_ai.py` | Shifted distance_km PSI 4.895; fairness selection ratio 0.7228 (flagged); oversight bands < 0.09 / >= 0.61 |
| 12 | `PYTHONPATH=. python scripts/partE_verify.py` | Wrote docs/verification_log.md (API checks exit 0; gates pass run 0, failing run 1) |

## Repository layout

| Folder / file | What is inside |
|---|---|
| `data/` | `generate_data.py` (unchanged) and the generated and cleaned CSV / JSON files; `oos_questions.json` (out-of-scope questions) |
| `src/` | reusable code: `cleaning.py` (Part A) and `features.py` (feature building and pipelines shared by training and serving) |
| `scripts/` | one script per part, run in the order of the table above |
| `models/` | saved pipelines (each under 25 MB), the cancellation threshold, the MLP weights and the assistant configuration |
| `experiments/` | `experiment_log.csv` with every Part B run |
| `app/` | `main.py` (FastAPI service), `llm.py` (local language models), `retrieval.py` (dense, BM25, hybrid, re-rank), `assistant.py` (triage, answers, judge) |
| `guardrails/` | input guard (two-level injection check, harmful-content policy) and output guard (personal data masking, link filter) |
| `prompts/` | triage, answer and judge prompts |
| `mlops/` | monitoring (logging and metrics), drift (PSI / KS) and release gates |
| `tests/` | `api_checks.py` |
| `reports/` | one Markdown report per part |
| `docs/` | model cards, decision records and risk register, verification log |
| `Dockerfile`, `.dockerignore` | container definition for the API |

## Free-path choices

- **Language model:** local Qwen/Qwen2.5-0.5B-Instruct through Hugging Face `transformers` (not the stub), greedy decoding. The level-2 security check uses Qwen/Qwen2.5-1.5B-Instruct (see decision 5 in `docs/decisions.md`). If a model cannot be loaded, the code falls back to the deterministic stub; setting `USE_STUB=1` forces the stub.
- **Embedding model:** sentence-transformers/all-MiniLM-L6-v2 (384 dimensions), not the TF-IDF stand-in.
- **Cross-encoder re-ranker:** cross-encoder/ms-marco-MiniLM-L-6-v2.
- **Compute:** Google Colab. Parts A to C and E on CPU; Part D on a free Colab T4 GPU only for speed (the same code runs on CPU, more slowly).
- **Docker:** not run. Colab cannot install or run Docker, so the `Dockerfile` is committed and the verification log contains the required statement and the commands a reviewer with Docker would use.

## How to run the API

A new engineer, from the repository root:

1. Install the packages (Python 3.11 or 3.12): `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`. The extra index installs the small CPU-only PyTorch build instead of the multi-gigabyte CUDA one (the Dockerfile does the same). On macOS, XGBoost also needs the OpenMP runtime: run `brew install libomp` first.
2. Create the data and models (only needed on a fresh machine without them): run commands 1 to 8 in the table above. Command 7 builds the Chroma store that `/support/ask` needs.
3. Start the service: `PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000`
4. Check it: `curl localhost:8000/health` returns `{"status":"ok"}`. Interactive documentation is served at the `/docs` path of the same address.
5. Example prediction:

```
curl -X POST localhost:8000/predict/eta -H "Content-Type: application/json" -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 640.0, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
```

Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` (same body), `POST /support/ask` (body `{"question": "..."}`). Every prediction is logged to `logs/predictions.jsonl` (gitignored) without personal data.
