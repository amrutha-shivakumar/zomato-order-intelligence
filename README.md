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

Built and run in Google Colab (Python 3). Parts A to C ran on CPU; Part D ran on a free Colab T4 GPU only to make Qwen faster (the code also runs on CPU, just slower). Language model: Qwen/Qwen2.5-0.5B-Instruct; embedding model: sentence-transformers/all-MiniLM-L6-v2; cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2; level-2 security check: Qwen/Qwen2.5-1.5B-Instruct (the 0.5B model flagged every benign message, so the bigger model of the same family is used only for this check).

## How to reproduce (run from the repository root)

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | orders.csv rows: 12400, unique 12000, duplicates 400; cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | Cleaned row count: 11960; train 9568 / test 2392 |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | FINAL test RMSE 5.578 (62.2% below baseline 14.750); Lasso chosen |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | XGBoost chosen (CV PR-AUC 0.260, near-tie); cost threshold 0.61; test cost 5317.7 vs 5562.3 INR per 1,000 at 0.5 |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | MLP 4,545 parameters; test PR-AUC 0.257 vs XGBoost 0.316; XGBoost recommended |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | K = 3 segments; z-score F1 1.000; item-based RMSE 1.006 vs global 1.175 |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | Chroma collection help_center built with 18 documents (all-MiniLM-L6-v2, 384 dimensions) |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | Triage accuracy 0.53 zero-shot vs 0.84 few-shot; rerank best (MRR 0.863); threshold 0.30 |
