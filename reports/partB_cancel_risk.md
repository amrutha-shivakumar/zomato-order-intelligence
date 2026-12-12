# Part B Stage 2 - Cancellation-risk classifier

Business costs: a missed cancellation (false negative) costs INR 120; an unnecessary confirmation call (false positive) costs INR 15. Same Part A split and Stage 1 preprocessing (leak-free features; drop='first' for logistic regression; full one-hot for trees).

## 9. Framing and imbalance

Positive class: `cancelled = 1`.

| cancelled | train | test |
|---|---|---|
| 0 | 8942 | 2235 |
| 1 | 626 | 157 |

- 'Never cancelled' dummy accuracy on test: **0.9344**. No-skill PR-AUC (positive rate): **0.0656**.
- Accuracy is misleading because the 'never cancelled' model gets 93.4% accuracy but catches zero cancellations, and ROC-AUC also looks good because it rewards correctly handling the huge pile of normal orders, even when most alarms are false positives. PR-AUC is preferred because it only looks at the rare cancelled orders and our alarms (precision and recall), so it shows how useful the model really is for catching cancellations.

## 10. Leakage audit

A logistic regression on only `refund_issued` and `delivery_time_min` reaches test ROC-AUC **0.9975** (reporting figure). Both columns are only known after the order outcome, so they are removed; everything below uses the leak-free feature set.

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | recorded after the order outcome; almost a copy of the label |
| delivery_time_min | excluded | only known after delivery, which happens after any cancellation decision |
| prep_time_min | excluded | actual kitchen time, only known after cooking (same decision as Stage 1) |
| rider_load | kept | known when the order is placed and the risk is scored (same decision as Stage 1) |

## 11. Logistic regression (test set, threshold 0.5)

| logistic regression | precision | recall | F1 | confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|
| default | 0.6500 | 0.0828 | 0.1469 | [[2228, 7], [144, 13]] |
| class_weight=balanced | 0.1660 | 0.7389 | 0.2710 | [[1652, 583], [41, 116]] |

Five test orders, predicted probability vs predicted class (default model):

| order_id | proba_cancel | predicted_class | actual |
|---|---|---|---|
| 100376 | 0.0212 | 0 | 0 |
| 105045 | 0.2219 | 0 | 0 |
| 105272 | 0.0099 | 0 | 0 |
| 104708 | 0.0079 | 0 | 0 |
| 101619 | 0.5448 | 1 | 1 |

Hand-computed from the confusion matrix (TP=13, FP=7, FN=144): precision 0.6500, recall 0.0828, F1 0.1469; asserted equal to the scikit-learn values.

## 12. Five approaches, stratified 5-fold CV (shuffle, seed 42, same folds)

SMOTE runs inside an `imblearn.pipeline.Pipeline`, so it oversamples only the training folds; validation folds and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | pr_auc_std | roc_auc |
|---|---|---|---|---|---|---|
| e_xgboost_scale_pos_weight | 0.1725 | 0.6182 | 0.2695 | 0.2604 | 0.0298 | 0.7745 |
| a_logreg_default | 0.5270 | 0.0575 | 0.1032 | 0.2596 | 0.0329 | 0.7788 |
| d_random_forest_class_weight | 0.2765 | 0.3340 | 0.3018 | 0.2568 | 0.0316 | 0.7733 |
| b_logreg_class_weight | 0.1529 | 0.6854 | 0.2499 | 0.2513 | 0.0320 | 0.7769 |
| c_logreg_smote | 0.1507 | 0.6790 | 0.2466 | 0.2510 | 0.0318 | 0.7741 |

Chosen by mean CV PR-AUC: **e_xgboost_scale_pos_weight**. Gap to the second-best = 0.0008, smaller than one fold standard deviation, so this is a near-tie; the stated criterion still decides.

## 13. Decision tree and pruning

| tree | train PR-AUC | test PR-AUC | gap |
|---|---|---|---|
| full depth | 1.0000 | 0.0801 | 0.9199 |
| pruned (max_depth=4, min_samples_leaf=50) | 0.2033 | 0.2071 | -0.0038 |

Root Gini impurity by hand: 1 - (0.0654^2 + 0.9346^2) = 0.1222916096; library 0.1222916096 (asserted equal).

Pruned tree rules (depth <= 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## 14. Threshold chosen by business cost

Thresholds 0.05 to 0.95 (step 0.01) swept on **training out-of-fold** probabilities of the chosen model; cost = (120 x FN + 15 x FP) / orders x 1,000.

| threshold | cost_per_1000 |
|---|---|
| 0.05 | 13368.00 |
| 0.10 | 12116.95 |
| 0.15 | 10666.81 |
| 0.20 | 9354.62 |
| 0.25 | 8348.14 |
| 0.30 | 7489.03 |
| 0.35 | 7012.44 |
| 0.40 | 6460.60 |
| 0.45 | 6084.34 |
| 0.50 | 5910.33 |
| 0.55 | 5806.86 |
| 0.60 | 5802.15 |
| 0.65 | 5875.84 |
| 0.70 | 5952.65 |
| 0.75 | 6179.97 |
| 0.80 | 6528.01 |
| 0.85 | 6981.08 |
| 0.90 | 7435.72 |
| 0.95 | 7769.65 |

Lowest-cost threshold: **0.61** (saved to models/cancel_threshold.json). Applied once to the test set:

| threshold | cost INR per 1,000 orders | recall | precision | confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|
| 0.6100 | 5317.7258 | 0.5541 | 0.2320 | [[1947, 288], [70, 87]] |
| 0.5000 | 5562.2910 | 0.6688 | 0.1823 | [[1764, 471], [52, 105]] |

## 15. SHAP explanation (XGBoost, tree explainer)

Global importance (mean absolute SHAP value, log-odds):

| index | mean_abs_shap |
|---|---|
| num__rider_load | 0.4863 |
| num__distance_km | 0.4630 |
| num__order_value_inr | 0.4456 |
| cat__payment_mode_cod | 0.4266 |
| num__promo_used | 0.2596 |

- **highest risk** (order 107570, P(cancel) = 0.955): base value -0.000; num__distance_km +0.849; cat__weather_heavy_rain +0.843; cat__payment_mode_cod +0.558; base + sum of SHAP = 3.0642 = raw margin 3.0642.
- **near median** (order 101224, P(cancel) = 0.275): base value -0.000; num__rider_load -0.530; num__order_value_inr -0.530; num__avg_prep_min +0.261; base + sum of SHAP = -0.9715 = raw margin -0.9715.
- **lowest risk** (order 104266, P(cancel) = 0.002): base value -0.000; num__avg_prep_min -1.602; num__rider_load -1.272; num__promo_used -1.102; base + sum of SHAP = -6.3872 = raw margin -6.3872.

- Order 107570 is very likely to be cancelled (about 95%) because it is a long-distance order placed in heavy rain and paid by cash on delivery, which all push the risk up. Order 101224 has a medium risk of about 27%: the rider has few other orders and the order value is low, which lower the risk, and the only factor raising it is that the restaurant usually takes longer to cook. Order 104266 is very unlikely to be cancelled because the restaurant cooks fast, the rider is not busy and a promo code was used, which all bring the risk down.

## 16. Saved artefacts

`models/cancel_pipeline.joblib` (build_features is its first step) and `models/cancel_threshold.json`.
