"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}          # excluded in the Part B leakage register, still monitored
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _psi(expected_share, actual_share):
    e = np.where(expected_share == 0, EPS, expected_share)
    a = np.where(actual_share == 0, EPS, actual_share)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, cur, bins=10):
    """10 bins whose edges are reference quantiles; duplicate edges dropped. Returns (psi, bins used)."""
    ref, cur = pd.Series(ref).dropna().to_numpy(), pd.Series(cur).dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = max(1, len(edges) - 1)
    if n_bins == 1:
        return 0.0, 1                                    # a single bin holds everything: PSI is 0 by definition
    inner = edges[1:-1]                                  # outer bins are open so no value falls outside
    e = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n_bins) / len(ref)
    a = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n_bins) / len(cur)
    return _psi(e, a), n_bins


def psi_weather(ref, cur):
    r = pd.Series(ref).fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS, fill_value=0).to_numpy()
    c = pd.Series(cur).fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS, fill_value=0).to_numpy()
    return _psi(r, c)


def status(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref_df, cur_df):
    rows = []
    for col in NUMERIC_INPUTS:
        ks = ks_2samp(ref_df[col].dropna(), cur_df[col].dropna())
        psi, n_bins = psi_numeric(ref_df[col], cur_df[col])
        rows.append((col + (" (not a model feature)" if col in NOT_MODEL_FEATURES else ""), n_bins,
                     ks.statistic, ks.pvalue, psi, status(psi)))
    w = psi_weather(ref_df["weather"], cur_df["weather"])
    rows.append(("weather (4 categories incl. missing)", 4, np.nan, np.nan, w, status(w)))
    return pd.DataFrame(rows, columns=["input", "bins used", "KS statistic", "KS p-value", "PSI", "status"])


def shifted_copy(test, seed=42):
    """distance_km + 4, and other rows (incl. missing weather) relabelled heavy_rain until it is 25% of rows."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    others = s.index[s["weather"] != "heavy_rain"]
    need = target - int((s["weather"] == "heavy_rain").sum())
    chosen = np.random.default_rng(seed).choice(others, need, replace=False)
    s.loc[chosen, "weather"] = "heavy_rain"
    return s, need, target
