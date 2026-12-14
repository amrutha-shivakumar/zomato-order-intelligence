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
- K = 3 because the WCSS drops sharply from 3,587 to 901 at K = 3 and then only slowly (812, 742 and so on), so that is the elbow; the Dunn index is also highest at K = 3 (0.334, far above every other K), meaning the groups are best separated there, so both measures agree.

## 2. Segment profiles (original, unscaled means)

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 |

- Group 0, Night Owl Big Spenders (338 customers): add more riders during late-night hours for faster delivery, and offer late-night restaurant deals on bills above INR 600. Group 1, Rare Spenders (842 customers): send a free-delivery offer for the next order, free delivery above a minimum order value, and occasional coupons to bring them back more often. Group 2, Promo Lovers (620 customers): offer a Gold membership with delivery benefits, so they stay loyal without needing a promo code on every order.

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

- A limitation of PCA is that each component is a blend of all four behaviour columns, so it is hard to explain what PC1 or PC2 means to a business user. PCA also only captures straight-line patterns, so groups with curved or more complex shapes could overlap after the reduction.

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

- I would deploy the z-score rule because it detected all 120 unusual orders correctly, with no false alarms. IQR gave 36 false alarms, while Isolation Forest detected 117 out of 120 using 5 columns. Z-score can fail when data is very uneven or when extreme values increase the average and standard deviation. This is called masking, where unusual values stop looking unusual. In our dataset, the skewness is around 10.5, which means the data is highly uneven. We also have 120 very large orders. Z-score still worked perfectly, probably because the planted orders were extremely large and easy to detect. It might not work as well with smaller or less obvious unusual orders.

## 5. Item-based collaborative filtering (interactions.csv)

Matrix sparsity: **0.9179** (19694 ratings over 3000 users x 80 restaurants). 20% of ratings held out at random (seed 42). User means and item-item cosine similarities between mean-centred restaurant columns (unrated = 0) are fitted on the 80% training ratings only.

Neighbour rule: among the restaurants the user rated in training with positive similarity to the target, keep the (at most) 10 most similar (ties: smaller restaurant_id); prediction = user mean + sum(similarity x centred rating) / sum(|similarity|). No positive-similarity neighbour: the user's mean; no training rating: the global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF | 1.0055 |

- The item-based predictor has the lower test RMSE (1.006 vs 1.175 for the global mean). Even though the rating matrix is 91.8% empty, the global mean gives every user the same guess, while the item-based method uses the few ratings each user gives on similar restaurants, which adds personal information even though the grid is mostly empty.

Top-5 recommendations after refitting on all ratings (restaurants the user already rated are excluded; ranked by predicted rating rounded to 6 decimals, ties broken by smaller restaurant_id):

| user_id | ratings by user | top-5 restaurants | predicted ratings |
|---|---|---|---|
| 1 | 7 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |
