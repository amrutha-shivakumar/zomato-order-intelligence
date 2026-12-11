"""Feature engineering and preprocessing shared by Part B, Part E and the API."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"
DIST_BINS = [0, 2, 5, np.inf]                 # short (<=2 km), medium (2-5 km], long (>5 km)
DIST_LABELS = ["short", "medium", "long"]

NUMERIC_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
                    "hour_sin", "hour_cos", "is_peak", "rest_freq", "rating", "avg_prep_min",
                    "price_tier", "dist_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns of orders.csv that are NOT model inputs, with the reason (leakage register)
EXCLUDED = {
    "order_id": "identifier, carries no information about the order",
    "customer_id": "identifier; would let the model memorise customers",
    "restaurant_id": "raw identifier; replaced by its training-set frequency (rest_freq)",
    "order_ts": "raw text; replaced by hour, hour_sin, hour_cos and is_peak",
    "delivery_time_min": "the Stage 1 target itself",
    "cancelled": "outcome of the order, only known afterwards",
    "refund_issued": "recorded after the order outcome (leaky)",
    "prep_time_min": "actual kitchen time is only known after cooking; the restaurant's avg_prep_min is used instead",
    "is_value_outlier": "Part A audit flag, not a business input",
}
# rider_load is KEPT: the number of orders already assigned to the rider is known when the estimate is shown.

_RESTAURANTS = None


def _restaurants():
    global _RESTAURANTS
    if _RESTAURANTS is None:
        _RESTAURANTS = pd.read_csv(RESTAURANTS_PATH)
    return _RESTAURANTS


def build_features(df, freq_counts):
    """Add model features to a copy of df. freq_counts = {restaurant_id: training order count}."""
    out = df.copy()
    rest = _restaurants()
    out = out.drop(columns=[c for c in ["cuisine", "rating", "avg_prep_min", "price_tier"] if c in out.columns])
    out = out.merge(rest, on="restaurant_id", how="left")                       # (a) join restaurants
    hour = pd.to_datetime(out["order_ts"]).dt.hour                               # (b) hour and peak flag
    out["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)                              # (c) cyclical hour
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)           # (d) frequency encoding
    out["dist_x_rain"] = out["distance_km"] * out["weather"].isin(["rain", "heavy_rain"]).astype(int)  # (e)
    out["distance_band"] = pd.cut(out["distance_km"], bins=DIST_BINS, labels=DIST_LABELS).astype(object)
    return out[FEATURES]


def make_preprocessor(linear=False):
    """Impute + scale numeric; impute + one-hot categorical. drop='first' for linear models."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first", handle_unknown="ignore") if linear else OneHotEncoder(handle_unknown="ignore")
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, linear=False):
    """build_features is the FIRST step, so the counts travel inside the saved pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=linear)),
        ("model", model),
    ])


def eta_validation_split(train):
    """The one ETA validation split used everywhere: 80/20 random split of the training set, seed 42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
