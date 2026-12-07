"""Cleaning, splitting, outlier flagging and imputation for orders.csv (Part A)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path="data/orders.csv"):
    """Load orders.csv keeping the text 'NA' as text (only empty cells become missing)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_count(df):
    """Total missing cells across the four columns that can be missing."""
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(df):
    """Apply cleaning steps 1-4 in order. Returns (clean_df, log_rows)."""
    log = [("raw", len(df), missing_count(df))]

    # Step 1: remove exact duplicate rows, keeping the first one
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(("1. remove exact duplicates", len(df), missing_count(df)))

    # Step 2: standardise strings
    df["city"] = df["city"].str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].str.strip().replace({"NA": np.nan})
    log.append(("2. standardise strings", len(df), missing_count(df)))

    # Step 3: correct types
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    year_first = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    day_first = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["order_ts"] = year_first.fillna(day_first)
    log.append(("3. correct types", len(df), missing_count(df)))

    # Step 4: remove impossible values (items == 0, negative distance)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].reset_index(drop=True)
    log.append(("4. remove impossible values", len(df), missing_count(df)))

    return df, log


def check_clean(df):
    """Assertions that must hold after cleaning; they fail loudly if not."""
    assert df.duplicated().sum() == 0, "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "timestamp before window"
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "timestamp after window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


def split_train_test(df, seed=42):
    """80/20 split stratified on cancelled."""
    return train_test_split(df, test_size=0.2, random_state=seed, stratify=df["cancelled"])


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences learned on the training set only."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < low) | (d["order_value_inr"] > high)).astype(int)
    return train, test, (low, high)


def impute_train_test(train, test):
    """Median for numeric columns and mode for weather, learned on train only."""
    medians = train[NUMERIC_IMPUTE_COLS].median()
    weather_mode = train["weather"].mode()[0]
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d[NUMERIC_IMPUTE_COLS] = d[NUMERIC_IMPUTE_COLS].fillna(medians)
        d["weather"] = d["weather"].fillna(weather_mode)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values remain"
    return train, test, medians, weather_mode
