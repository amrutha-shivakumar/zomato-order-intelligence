# Model card: cancellation-risk model

**Files:** `models/cancel_pipeline.joblib` (`build_features` -> preprocessing -> XGBoost with `scale_pos_weight`) and `models/cancel_threshold.json` (threshold 0.61).

## Intended use
- Score each new order for its risk of cancellation, so the operations team can confirm risky orders before a rider is dispatched.
- Not intended for refusing orders, or for treating customers differently on price.

## Training data
- `data/train.csv`: 9,568 synthetic orders, 6.5% cancelled. The same leak-free features as the ETA model (`refund_issued` and `delivery_time_min` are excluded because they are only known after the outcome).

## Metrics
- 5-fold CV PR-AUC 0.260 (a near-tie with logistic regression); test PR-AUC 0.316, against a no-skill value of 0.066.
- At the cost-chosen threshold of 0.61, the test recall is 55% and the precision 23%. The cost is INR 5,318 per 1,000 orders, against INR 5,562 at 0.5 (missed cancellation = INR 120, confirmation call = INR 15).
- Fairness by city: selection ratio 0.72 (flagged below 0.80); see `reports/partE_serving_and_responsible_ai.md`.

## Limitations
- The positive class is rare, so most flags are false alarms (precision about 23%), and there are few positives per city.
- The strongest drivers (rider load, distance, order value, cash on delivery, promo) are correlations, not causes.

## Ethical considerations
- Flags should trigger help (a confirmation), never a penalty for the customer.
- Cash-on-delivery is a strong input and can correlate with income. Monitor whether some groups are flagged much more often.
- Every flag can be explained with SHAP, so a human can review it.
