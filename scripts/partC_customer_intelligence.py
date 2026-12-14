"""Part C: customer segmentation, anomaly detection and item-based restaurant recommender.
Writes reports/partC_customer_intelligence.md.
Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
out = []


def md_table(df, index=False, floatfmt=".4f"):
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                         for v in row) + " |")
    return "\n".join(lines)


# =================== 1. Segmentation ===================
cust = pd.read_csv("data/customers.csv")
BEH = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[BEH])
D = squareform(pdist(Z))                      # all pairwise distances, used for the Dunn index


def dunn_index(D, labels):
    """min distance between points of different clusters / max distance between points of the same cluster."""
    same = labels[:, None] == labels[None, :]
    return D[~same].min() / D[same].max()


k_rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    k_rows.append((k, km.inertia_, dunn_index(D, km.labels_)))
k_df = pd.DataFrame(k_rows, columns=["K", "within_cluster_SS", "dunn_index"])
print(k_df.round(4).to_string(index=False))
CHOSEN_K = 3
km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=SEED).fit(Z)
cust["segment"] = km.labels_
profile = cust.groupby("segment")[BEH].mean()
profile.insert(0, "size", cust.segment.value_counts().sort_index())
print(f"Chosen K = {CHOSEN_K}; segment profiles:\n{profile.round(2)}")

pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
assert abs(evr.sum() - 1) < 1e-6
evr_df = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained_variance_ratio": evr,
                       "cumulative": np.cumsum(evr)})
cent2d = pca.transform(km.cluster_centers_)[:, :2]
cent_df = pd.DataFrame({"segment": range(CHOSEN_K), "PC1": cent2d[:, 0], "PC2": cent2d[:, 1]})
print(f"PCA explained variance {np.round(evr, 4).tolist()}; components for 95%: {n95}")

out += ["# Part C - Customer segmentation, anomaly detection and recommendation", "",
        "## 1. Segmentation (K-Means on the four standardised behaviour columns, 10 initialisations, seed 42)", "",
        "Dunn index = minimum distance between points in different clusters / maximum distance between points in "
        "the same cluster (computed from this definition with all pairwise distances; higher is better).", "",
        md_table(k_df), "",
        f"Chosen K = **{CHOSEN_K}**.",
        "- K = 3 because the WCSS drops sharply from 3,587 to 901 at K = 3 and then only slowly (812, 742 and so on), so that is the elbow; the Dunn index is also highest at K = 3 (0.334, far above every other K), meaning the groups are best separated there, so both measures agree.", "",
        "## 2. Segment profiles (original, unscaled means)", "", md_table(profile, index=True, floatfmt=".2f"), "",
        "- Group 0, Night Owl Big Spenders (338 customers): add more riders during late-night hours for faster delivery, and offer late-night restaurant deals on bills above INR 600. Group 1, Rare Spenders (842 customers): send a free-delivery offer for the next order, free delivery above a minimum order value, and occasional coupons to bring them back more often. Group 2, Promo Lovers (620 customers): offer a Gold membership with delivery benefits, so they stay loyal without needing a promo code on every order.", "",
        "PCA on the four standardised features:", "", md_table(evr_df), "",
        f"Components needed to keep 95% of the variance: **{n95}**. Explained-variance ratios sum to {evr.sum():.6f}.", "",
        "Cluster centroids in the first two principal components:", "", md_table(cent_df), "",
        "- A limitation of PCA is that each component is a blend of all four behaviour columns, so it is hard to explain what PC1 or PC2 means to a business user. PCA also only captures straight-line patterns, so groups with curved or more complex shapes could overlap after the reduction.", ""]

# =================== 3-4. Anomaly detection ===================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
AN_FEATS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[AN_FEATS] = orders[AN_FEATS].fillna(orders[AN_FEATS].median())
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
y_true = orders["order_id"].isin(truth).astype(int).to_numpy()
print(f"Cleaned orders: {len(orders)}; injected anomalies still present: {y_true.sum()}")

v = orders["order_value_inr"]
z = (v - v.mean()) / v.std()
q1, q3 = v.quantile([0.25, 0.75])
iqr = q3 - q1


def iforest(contamination):
    return (IsolationForest(contamination=contamination, random_state=SEED)
            .fit_predict(orders[AN_FEATS]) == -1).astype(int)


def score(name, flags):
    return dict(method=name, flagged=int(flags.sum()), true_positives=int((flags & y_true).sum()),
                precision=precision_score(y_true, flags, zero_division=0), recall=recall_score(y_true, flags),
                f1=f1_score(y_true, flags))


an_df = pd.DataFrame([
    score("z-score on order_value_inr (|z| > 3)", (z.abs() > 3).astype(int).to_numpy()),
    score("IQR rule on order_value_inr (1.5 x IQR)", ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).astype(int).to_numpy()),
    score("isolation forest (contamination 0.01)", iforest(0.01)),
])
sens_df = pd.DataFrame([score(f"isolation forest (contamination {c})", iforest(c)) for c in (0.005, 0.01, 0.02)])
print(an_df.round(4).to_string(index=False))
print(sens_df.round(4).to_string(index=False))
skew_value = float(v.skew())

out += ["## 3. Anomaly detection (cleaned orders, train + test, missing numeric values imputed with the median)", "",
        f"{len(orders)} cleaned orders; {y_true.sum()} of the 120 injected anomalies survived cleaning and are scored "
        "against anomaly_truth.csv.", "", md_table(an_df), "",
        "## 4. Sensitivity of the isolation forest", "", md_table(sens_df), "",
        f"Skewness of order_value_inr (Part A, training set: 10.576; here, all cleaned orders: {skew_value:.3f}).", "",
        "- I would deploy the z-score rule because it detected all 120 unusual orders correctly, with no false alarms. IQR gave 36 false alarms, while Isolation Forest detected 117 out of 120 using 5 columns. Z-score can fail when data is very uneven or when extreme values increase the average and standard deviation. This is called masking, where unusual values stop looking unusual. In our dataset, the skewness is around 10.5, which means the data is highly uneven. We also have 120 very large orders. Z-score still worked perfectly, probably because the planted orders were extremely large and easy to detect. It might not work as well with smaller or less obvious unusual orders.", ""]

# =================== 5. Item-based collaborative filtering ===================
inter = pd.read_csv("data/interactions.csv")
n_users, n_items = 3000, 80
sparsity = 1 - len(inter) / (n_users * n_items)
train_r, test_r = train_test_split(inter, test_size=0.2, random_state=SEED)


def fit_cf(ratings):
    """User means, mean-centred matrix (unrated = 0), item-item cosine similarity."""
    R = np.full((n_users + 1, n_items + 1), np.nan)
    R[ratings.user_id.to_numpy(), ratings.restaurant_id.to_numpy()] = ratings.rating.to_numpy()
    counts = (~np.isnan(R)).sum(axis=1)
    sums = np.nansum(R, axis=1)
    user_mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    C = np.where(np.isnan(R), 0.0, R - user_mean[:, None])
    norms = np.linalg.norm(C, axis=0)
    norms[norms == 0] = 1.0
    S = (C.T @ C) / np.outer(norms, norms)
    return R, C, user_mean, S, ratings.rating.mean()


def predict(model, u, i, k=10):
    R, C, user_mean, S, global_mean = model
    if np.isnan(user_mean[u]):
        return global_mean
    rated = np.where(~np.isnan(R[u]))[0]
    rated = rated[(rated != i) & (S[i, rated] > 0)]
    if len(rated) == 0:
        return user_mean[u]
    order = np.lexsort((rated, -S[i, rated]))       # highest similarity first, ties -> smaller restaurant_id
    nb = rated[order][:k]
    w = S[i, nb]
    return user_mean[u] + (w * C[u, nb]).sum() / np.abs(w).sum()


cf = fit_cf(train_r)
y = test_r.rating.to_numpy()
pred_cf = np.array([predict(cf, u, i) for u, i in zip(test_r.user_id, test_r.restaurant_id)])
rmse_global = float(np.sqrt(np.mean((y - cf[4]) ** 2)))
rmse_item = float(np.sqrt(np.mean((y - pred_cf) ** 2)))
print(f"Sparsity {sparsity:.4f}; test RMSE global mean {rmse_global:.4f}, item-based {rmse_item:.4f}")

full = fit_cf(inter)
top_rows = []
for u in (1, 2, 3):
    seen = set(inter.loc[inter.user_id == u, "restaurant_id"])
    cands = [(round(predict(full, u, i), 6), i) for i in range(1, n_items + 1) if i not in seen]
    top = sorted(cands, key=lambda t: (-t[0], t[1]))[:5]
    top_rows.append((u, len(seen), ", ".join(str(i) for _, i in top), ", ".join(f"{p:.3f}" for p, _ in top)))
    print(f"  user {u}: {[i for _, i in top]}")
top_df = pd.DataFrame(top_rows, columns=["user_id", "ratings by user", "top-5 restaurants", "predicted ratings"])

out += ["## 5. Item-based collaborative filtering (interactions.csv)", "",
        f"Matrix sparsity: **{sparsity:.4f}** ({len(inter)} ratings over {n_users} users x {n_items} restaurants). "
        "20% of ratings held out at random (seed 42). User means and item-item cosine similarities between "
        "mean-centred restaurant columns (unrated = 0) are fitted on the 80% training ratings only.", "",
        "Neighbour rule: among the restaurants the user rated in training with positive similarity to the target, keep "
        "the (at most) 10 most similar (ties: smaller restaurant_id); prediction = user mean + sum(similarity x centred "
        "rating) / sum(|similarity|). No positive-similarity neighbour: the user's mean; no training rating: the global "
        "training mean.", "",
        f"| predictor | test RMSE |", "|---|---|", f"| global training mean | {rmse_global:.4f} |",
        f"| item-based CF | {rmse_item:.4f} |", "",
        "- The item-based predictor has the lower test RMSE (1.006 vs 1.175 for the global mean). Even though the rating matrix is 91.8% empty, the global mean gives every user the same guess, while the item-based method uses the few ratings each user gives on similar restaurants, which adds personal information even though the grid is mostly empty.", "",
        "Top-5 recommendations after refitting on all ratings (restaurants the user already rated are excluded; "
        "ranked by predicted rating rounded to 6 decimals, ties broken by smaller restaurant_id):", "",
        md_table(top_df), ""]

with open("reports/partC_customer_intelligence.md", "w") as f:
    f.write("\n".join(out))
print("Wrote reports/partC_customer_intelligence.md")
