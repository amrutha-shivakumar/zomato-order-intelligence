# Part A - Data foundation and statistical audit

All statistics below (fences, medians, mode, skewness, tests) are computed on the **training set only**; the test set is only transformed with them.

## Cleaning log

| step | rows | missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1. remove exact duplicates | 12000 | 1200 |
| 2. standardise strings | 12000 | 1440 |
| 3. correct types | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. split 80/20 (train / test) | 9568 / 2392 | 1148 / 289 |
| 6. flag value outliers (train / test flagged) | 124 / 30 | - |
| 7. impute (train / test) | 9568 / 2392 | 0 / 0 |

Cleaned row count: **11960**. IQR fences for order_value_inr (from train): -589.0 to 2059.0. Imputation values (from train): distance_km median = 3.56, prep_time_min median = 18.2, rider_load median = 2.0, weather mode = clear.

## Merged training table: delivery time and cancellation by city and weather

Left joins with indicators `_merge_restaurant` and `_merge_customer`; no row is `left_only`.

| city | weather | mean_delivery_time | order_count | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

## Percentage of orders above 60 minutes per city

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |

## NumPy check

Recomputed with Boolean masks and axis sums (no Python loops over rows). Max absolute difference vs pandas: per-city percentage 0.00e+00, 5x3 mean matrix 1.42e-14 (both below 1e-6).

## Exploratory analysis (training set)

### Skewness before and after log1p

| column | skew_before | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.576 | 0.674 |

### Top 3 features correlated with delivery_time_min

| index | pearson_r |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

### Data-quality table

| dimension | defect | rows affected (raw file) | fixed by |
|---|---|---|---|
| accuracy | items = 0 or distance_km < 0 | 40 | step 4 |
| completeness | missing numeric cells + weather text 'NA' | 1491 | step 2 (NA to missing); imputed after split |
| consistency | day-first dates / non-standard city / value stored as text | 2484 / 1481 / 1254 | steps 2 and 3 |
| timeliness | timestamp outside 2026-01-01 to 2026-04-30 or in the future | 0 | none found |

## Hypothesis tests (training set, significance level 0.05)

### Test 1: delivery time, clear vs rain

- Normality check (Shapiro-Wilk, 500 random rows each, seed 42): p(clear) = 4.31e-10, p(rain) = 3.07e-07. At least one sample is not normal, so the Mann-Whitney U test is used.
- H0: delivery times in clear and rain weather come from the same distribution (equal centre).
- H1: delivery times differ between clear and rain weather.
- Test statistic = 91352.000, p-value = 1.73e-13, alpha = 0.05 -> reject H0.
- Business decision: Rain orders take significantly longer than clear-weather orders, so the app should show a longer ETA when it is raining, so customers are not given false promises about the delivery time.

### Test 2: delivery time across the five cities

- H0: the five cities have the same delivery-time centre.
- H1: at least one city differs.
- Kruskal-Wallis test: statistic = 2.994, p-value = 0.559 -> fail to reject H0.
- Business meaning: The test found no significant difference in delivery time across the five cities, so there is no need for a separate rule or model for each city, and one model can be rolled out in all cities.

### Test 3: payment mode vs cancellation (chi-square test of independence)

- H0: payment mode and cancellation are independent.
- H1: they are associated.
- chi-square = 182.225, dof = 3, p-value = 2.92e-39 -> reject H0.

Observed:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

- Why this is not causation: Payment mode and cancellation are associated, but this does not prove that cash on delivery causes cancellation, because other factors such as distance, new customers or big orders may be causing the cancellations, so choosing cash is not necessarily the reason orders are cancelled.

### Test 4: 95% confidence interval of mean delivery_time_min

- x-bar = 53.917, s = 14.557, n = 9568; CI = x-bar +/- 1.96 s / sqrt(n) = (53.625, 54.208).
- Interpretation: If we repeated this sampling many times, about 95% of the intervals built this way would contain the true average delivery time.
- Type I and Type II error for test 1: A Type I error would mean the app shows a longer delivery time when it rains even though rain is not really slowing deliveries, so customers may order from somewhere else; a Type II error would mean rain really does slow deliveries but the app still shows the normal time, so customers get false promises, leading to bad ratings and more refund requests.
