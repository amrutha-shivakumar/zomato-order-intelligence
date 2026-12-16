# Model card: delivery-time (ETA) model

**File:** `models/eta_pipeline.joblib` (scikit-learn pipeline: `build_features` -> imputation, scaling, one-hot -> Lasso regression). The SHA-256 is in `reports/partB_eta_model.md`.

## Intended use
- Estimate how many minutes an order will take to arrive, shown to the customer when the order is placed.
- Not intended for judging rider or restaurant performance, or for pricing.

## Training data
- `data/train.csv`: 9,568 synthetic orders (80% of the 11,960 cleaned orders, January to April 2026, five cities), produced by `data/generate_data.py`. The test set (2,392 orders) was used once.
- Inputs: distance, rider load, items, order value, promo, hour (sine/cosine and peak flag), restaurant popularity, rating, average preparation time, price tier, distance x rain, city, weather, payment mode, cuisine and distance band. Excluded: identifiers, outcomes and `prep_time_min` (only known after cooking).

## Metrics (test set)
- RMSE 5.58 min (baseline 14.75 min, 62% lower), MAE 4.15 min, R-squared 0.857.
- By segment: RMSE 4.2 (short, <= 2 km), 4.8 (medium), 5.7 (long, > 5 km) and about 14 min when the distance is missing. By city, Pune is the weakest (6.3) and the others are 5.3 to 5.5.

## Limitations
- Accuracy drops sharply when the distance is missing, and errors grow with distance.
- Trained on four months of synthetic data: festivals, strikes, new cities or new restaurants may behave differently.

## Ethical considerations
- An optimistic ETA creates false promises. For long or uncertain orders, the app should show a range instead of a single number.
- The model uses no personal identifiers. City is an input, so per-city errors should be monitored so that no city is consistently given worse estimates.
