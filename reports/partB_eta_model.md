# Part B Stage 1 - Delivery-time (ETA) regression

## 1. Problem framing

- Target: `delivery_time_min` (minutes). Problem type: regression. Success metric: RMSE in minutes.
- Baseline: predict the training-set mean (53.917 min) for every order. Baseline test RMSE = **14.750** (reporting figure only).
- Success criterion: final test RMSE at least 30% below baseline, i.e. <= **10.325**.
- A trustworthy delivery estimate matters because customers plan around it; when the promised time matches the real arrival, they trust the app more, have a smoother experience and raise fewer complaints.

## 2. Features and leakage register

`build_features(df, freq_counts)` joins restaurants.csv, extracts hour and a peak flag (19-21), encodes hour with sine/cosine, frequency-encodes restaurant_id with training-set counts, and adds `dist_x_rain` (interaction) and `distance_band` (binned). It is the first step of every pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. The counts use no target, so computing them once on the whole training set is acceptable.

Linear-family design matrix with intercept: rank = **30**, columns + 1 = **30** (full rank, thanks to `OneHotEncoder(drop='first')`).

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier, carries no information about the order |
| customer_id | excluded | identifier; would let the model memorise customers |
| restaurant_id | excluded | raw identifier; replaced by its training-set frequency (rest_freq) |
| order_ts | excluded | raw text; replaced by hour, hour_sin, hour_cos and is_peak |
| delivery_time_min | excluded | the Stage 1 target itself |
| cancelled | excluded | outcome of the order, only known afterwards |
| refund_issued | excluded | recorded after the order outcome (leaky) |
| prep_time_min | excluded | actual kitchen time is only known after cooking; the restaurant's avg_prep_min is used instead |
| is_value_outlier | excluded | Part A audit flag, not a business input |
| rider_load | kept | orders already assigned to the rider are known when the estimate is shown |

## 3. Linear regression and kNN

Three largest linear-regression coefficients (features are scaled; a dummy's coefficient is the difference from its baseline category, the first category alphabetically):

| index | coef_minutes |
|---|---|
| cat__weather_heavy_rain | 14.029 |
| num__distance_km | 11.264 |
| cat__weather_rain | 5.963 |

- With everything else the same, heavy rain adds about 14 minutes and normal rain about 6 minutes compared with the baseline category (clear weather), and every extra 2.7 km (one standard deviation of distance) adds about 11.3 minutes, roughly 4.2 minutes per km.

kNN: 5-fold CV RMSE per k (best k = **13**):

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.162 | 0.261 |
| 5 | 7.738 | 0.210 |
| 7 | 7.538 | 0.236 |
| 9 | 7.466 | 0.258 |
| 11 | 7.422 | 0.256 |
| 13 | 7.419 | 0.252 |
| 15 | 7.423 | 0.240 |
| 17 | 7.434 | 0.237 |
| 19 | 7.450 | 0.237 |
| 21 | 7.465 | 0.233 |
| 23 | 7.474 | 0.237 |
| 25 | 7.490 | 0.242 |
| 27 | 7.508 | 0.238 |
| 29 | 7.530 | 0.239 |
| 31 | 7.541 | 0.234 |

## 4. Regularisation

Chosen alphas: Ridge 0.4642, Lasso 0.01668, ElasticNet 0.0003594.

| model | alpha | cv_rmse_mean |
|---|---|---|
| Ridge | 0.001 | 5.417 |
| Ridge | 0.004642 | 5.417 |
| Ridge | 0.02154 | 5.417 |
| Ridge | 0.1 | 5.417 |
| Ridge | 0.4642 | 5.417 |
| Ridge | 2.154 | 5.417 |
| Ridge | 10 | 5.418 |
| Ridge | 46.42 | 5.437 |
| Ridge | 215.4 | 5.583 |
| Ridge | 1000 | 6.012 |
| Lasso | 0.0001 | 5.417 |
| Lasso | 0.0003594 | 5.417 |
| Lasso | 0.001292 | 5.417 |
| Lasso | 0.004642 | 5.415 |
| Lasso | 0.01668 | 5.414 |
| Lasso | 0.05995 | 5.43 |
| Lasso | 0.2154 | 5.631 |
| Lasso | 0.7743 | 6.349 |
| Lasso | 2.783 | 8.342 |
| Lasso | 10 | 13.5 |
| ElasticNet | 0.0001 | 5.417 |
| ElasticNet | 0.0003594 | 5.417 |
| ElasticNet | 0.001292 | 5.417 |
| ElasticNet | 0.004642 | 5.42 |
| ElasticNet | 0.01668 | 5.452 |
| ElasticNet | 0.05995 | 5.616 |
| ElasticNet | 0.2154 | 6.015 |
| ElasticNet | 0.7743 | 7.163 |
| ElasticNet | 2.783 | 10.3 |
| ElasticNet | 10 | 13.65 |

Lasso set **11** coefficients exactly to zero: num__items, num__hour_sin, num__rest_freq, num__rating, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_North Indian, cat__cuisine_Pizza.

- Lasso can set coefficients exactly to zero because its penalty uses the absolute value and pushes with the same strength regardless of the size of the number, while Ridge's squared penalty pushes more and more weakly as a coefficient gets small, so the coefficient gets close to zero but never exactly zero.

## 5. Tree ensembles (ETA validation split: 80/20 of train, seed 42)

- Random forest OOB R2 = 0.8369; R2 on the 20% ETA validation split = 0.8358; test R2 = 0.8320 (reporting figure only).
- XGBoost with early stopping on the ETA validation split: best iteration = **137**.

Top five features by two methods (random forest):

| impurity_feature | impurity | permutation_feature | permutation_rmse_increase |
|---|---|---|---|
| num__distance_km | 0.6698 | distance_km | 10.5314 |
| num__avg_prep_min | 0.1292 | restaurant_id | 2.9050 |
| num__dist_x_rain | 0.0571 | weather | 2.3669 |
| num__rider_load | 0.0305 | order_ts | 0.8213 |
| num__is_peak | 0.0238 | rider_load | 0.7325 |

- Impurity importance measures how much the trees used a clue on the training data, while permutation importance measures how much worse predictions get on new data when that clue is shuffled, so a clue can rank high on impurity but low on permutation if another, overlapping clue (for example the restaurant) carries the same information or if the trees over-used it on training data.

## 6. Tuning and experiment log

Exhaustive grid search: random forest (max_depth x min_samples_leaf, 9 configurations). Randomised search: XGBoost (20 sampled configurations). Every run is in `experiments/experiment_log.csv`; `data_version` is the SHA-256 of data/train.csv. The model is chosen by lowest mean CV RMSE; the test set is used once, for the FINAL row.

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|
| linreg | LinearRegression | 5.4174 | 0.1694 | 5.4152 |  |  |  |  |
| knn_k13 | KNeighborsRegressor | 7.4188 | 0.2522 | 7.2876 |  |  |  |  |
| ridge | Ridge | 5.4174 | 0.1694 | 5.4149 |  |  |  | alpha chosen by 5-fold CV over a 10-value log grid |
| lasso | Lasso | 5.4142 | 0.1691 | 5.4063 |  |  |  | alpha chosen by 5-fold CV over a 10-value log grid |
| elasticnet | ElasticNet | 5.4173 | 0.1694 | 5.4142 |  |  |  | alpha chosen by 5-fold CV over a 10-value log grid |
| rf_default | RandomForestRegressor | 5.8493 | 0.1660 | 5.7980 |  |  |  |  |
| xgb_early_stop | XGBRegressor | 5.5641 | 0.1689 | 5.5386 |  |  |  | n_estimators = best early-stopping iteration + 1 (no early stopping inside CV) |
| rf_grid_best | RandomForestRegressor | 5.8278 | 0.1706 | 5.7722 |  |  |  | exhaustive grid search, 9 configurations |
| xgb_random_1 | XGBRegressor | 5.5465 | 0.1774 | 5.5226 |  |  |  | randomised search (20 configurations), rank 1 |
| xgb_random_2 | XGBRegressor | 5.5614 | 0.1731 | 5.5464 |  |  |  | randomised search (20 configurations), rank 2 |
| xgb_random_3 | XGBRegressor | 5.5626 | 0.1702 | 5.5226 |  |  |  | randomised search (20 configurations), rank 3 |
| xgb_random_4 | XGBRegressor | 5.5666 | 0.1580 | 5.5481 |  |  |  | randomised search (20 configurations), rank 4 |
| FINAL | Lasso | 5.4142 | 0.1691 | 5.4063 | 5.5785 | 4.1476 | 0.8569 | refit of lasso on the whole training set; test set used once |

**Result:** chosen model `lasso`; test RMSE **5.578**, MAE 4.148, R2 0.8569. That is **62.2%** below the baseline, so the 30% target is **met**.

## 7. Residuals and segments (test set)

Residual (actual minus predicted): mean 0.007, standard deviation 5.580.

By city:

| city | n | rmse | resid_std |
|---|---|---|---|
| Bengaluru | 518 | 5.281 | 5.286 |
| Delhi | 450 | 5.477 | 5.481 |
| Hyderabad | 426 | 5.431 | 5.437 |
| Mumbai | 525 | 5.419 | 5.421 |
| Pune | 473 | 6.256 | 6.256 |

By distance band (cut points 2 km and 5 km); test orders with missing distance are a separate row:

| band | n | rmse | resid_std |
|---|---|---|---|
| short (<=2 km) | 540 | 4.188 | 4.190 |
| medium (2-5 km] | 1075 | 4.780 | 4.782 |
| long (>5 km) | 686 | 5.682 | 5.685 |
| distance missing | 91 | 14.162 | 14.153 |

- The error grows with distance (RMSE 4.2 min for short, 4.8 for medium and 5.7 for long orders), so for long-distance orders the app should show a wider range, such as 45-55 minutes, instead of one exact number.
- A typical estimate is off by about 4.1 minutes. The model is least reliable for orders with a missing distance (about 14 minutes of error), because distance is the most important clue, and it is a little worse in Pune (about 6.3 minutes) than in the other cities (about 5.3 to 5.5). It was trained on four months of synthetic data, so unusual situations such as strikes, festivals or a new city would need more data and retraining.

## 8. Artefact

`models/eta_pipeline.joblib` (0.003 MB, saved with compress=3), SHA-256 `6a9f3150e8c246d9d1ad099d3b4298fb780e4f0fc19296b1dc9c7dbd97136235`. It reloads and predicts rows of data/test.csv. A model file must never be loaded from an untrusted source, because unpickling can run arbitrary code.
