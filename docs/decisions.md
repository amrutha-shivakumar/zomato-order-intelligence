# Decision records

## 1. Exclude `prep_time_min` from the models, and keep `rider_load`
- **Context:** the actual kitchen time is only known after cooking. The number of orders already assigned to the rider is known when the estimate is shown.
- **Decision:** exclude `prep_time_min` and use the restaurant's `avg_prep_min` instead. Keep `rider_load`.
- **Consequence:** there is no leakage, and the API needs only order-time inputs. Drift monitoring still tracks `prep_time_min` as "not a model feature".

## 2. Choose the cancellation threshold by business cost, not at 0.5
- **Context:** a missed cancellation costs INR 120, and a confirmation call costs INR 15.
- **Decision:** sweep the thresholds on training out-of-fold probabilities and pick the cheapest, 0.61.
- **Consequence:** the test cost falls from INR 5,562 to INR 5,318 per 1,000 orders. The threshold must be revisited if the costs change.

## 3. Serve XGBoost rather than the neural network
- **Context:** the MLP challenger reached a test PR-AUC of 0.257, against 0.316 for XGBoost, at a higher cost.
- **Decision:** serve XGBoost and keep the MLP as an experiment.
- **Consequence:** SHAP explanations are available for every flag, and the model is cheaper to run and maintain.

## 4. Refuse low-similarity questions in the support assistant
- **Context:** a small model can invent policies.
- **Decision:** below the chosen similarity threshold, return the fixed refusal string without generating anything.
- **Consequence:** fewer made-up answers, at the cost of refusing some answerable questions.

# Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Data drift (new city, weather patterns) | medium | ETA and risk become unreliable | weekly PSI/KS checks; retrain when PSI > 0.2 |
| Unfair flag rates across cities | medium | some customers are contacted much more often | monthly fairness report; per-city thresholds if the ratio stays below 0.8 |
| Prompt injection against the assistant | medium | policy leaks or harmful output | two-level input guard, output guard, refusal threshold |
| Personal data in logs | low | privacy breach | logs store no request bodies or identifiers; output guard masks PII |
| Loading a tampered model file | low | arbitrary code execution | load joblib files only from this repository; check the SHA-256 |
