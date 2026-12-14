# Part C - Customer segmentation, anomaly detection and recommendation

## 1. Segmentation (K-Means on the four standardised behaviour columns, 10 initialisations, seed 42)

Dunn index = minimum distance between points in different clusters / maximum distance between points in the same cluster (computed from this definition with all pairwise distances; higher is better).

| K | within_cluster_SS | dunn_index |
|---|---|---|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Chosen K = **3**.
- WRITE IN YOUR OWN WORDS: why K = 3, using both columns (where the elbow is, and what the Dunn index says).

## 2. Segment profiles (original, unscaled means)

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 |

- WRITE IN YOUR OWN WORDS: a business name for each segment and one concrete marketing or operations action per segment.

PCA on the four standardised features:

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed to keep 95% of the variance: **3**. Explained-variance ratios sum to 1.000000.

Cluster centroids in the first two principal components:

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

- WRITE IN YOUR OWN WORDS (two sentences): a limitation of PCA for these data.

## 3. Anomaly detection (cleaned orders, train + test, missing numeric values imputed with the median)

11960 cleaned orders; 120 of the 120 injected anomalies survived cleaning and are scored against anomaly_truth.csv.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score on order_value_inr (|z| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on order_value_inr (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity of the isolation forest

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| isolation forest (contamination 0.005) | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest (contamination 0.02) | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Skewness of order_value_inr (Part A, training set: 10.576; here, all cleaned orders: 10.457).

- WRITE IN YOUR OWN WORDS (at most 120 words): which method you would deploy, judging from the tables, and when a z-score rule fails (strong skew, the mean and standard deviation being pulled by many extreme values) and whether those conditions are present here.

## 5. Item-based collaborative filtering (interactions.csv)

Matrix sparsity: **0.9179** (19694 ratings over 3000 users x 80 restaurants). 20% of ratings held out at random (seed 42). User means and item-item cosine similarities between mean-centred restaurant columns (unrated = 0) are fitted on the 80% training ratings only.

Neighbour rule: among the restaurants the user rated in training with positive similarity to the target, keep the (at most) 10 most similar (ties: smaller restaurant_id); prediction = user mean + sum(similarity x centred rating) / sum(|similarity|). No positive-similarity neighbour: the user's mean; no training rating: the global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF | 1.0055 |

- WRITE IN YOUR OWN WORDS: which RMSE is lower and one reason grounded in the sparsity figure.

Top-5 recommendations after refitting on all ratings (restaurants the user already rated are excluded; ranked by predicted rating rounded to 6 decimals, ties broken by smaller restaurant_id):

| user_id | ratings by user | top-5 restaurants | predicted ratings |
|---|---|---|---|
| 1 | 7 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |
