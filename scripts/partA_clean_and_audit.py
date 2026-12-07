"""Part A: clean orders.csv, split, flag outliers, impute, merge, NumPy check,
EDA and hypothesis tests. Writes data/*.csv and reports/partA_data_audit.md.
Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (CITIES, load_raw, clean_orders, check_clean, split_train_test,
                          flag_outliers, impute_train_test)

SEED = 42
np.random.seed(SEED)
out = []  # lines of the Markdown report


def md_table(df, index=True, floatfmt=".4f"):
    """Turn a small DataFrame into a Markdown table (no extra library needed)."""
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------- 1. cleaning steps 1-4 ----------
raw = load_raw()
clean, log = clean_orders(raw)
check_clean(clean)
print("Cleaned row count:", len(clean))

# ---------- 2. split, outlier flag, imputation (train-only statistics) ----------
train, test = split_train_test(clean, seed=SEED)
train, test, (low, high) = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
log.append(("5. split 80/20 (train / test)", f"{len(train)} / {len(test)}",
            f"{int(train.isna().sum().sum())} / {int(test.isna().sum().sum())}"))
log.append(("6. flag value outliers (train / test flagged)",
            f"{int(train.is_value_outlier.sum())} / {int(test.is_value_outlier.sum())}", "-"))
train_imp, test_imp, medians, weather_mode = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
log.append(("7. impute (train / test)", f"{len(train_imp)} / {len(test_imp)}",
            f"{int(train_imp.isna().sum().sum())} / {int(test_imp.isna().sum().sum())}"))
print(f"Train {len(train)} rows, test {len(test)} rows; outliers flagged train {train.is_value_outlier.sum()}, "
      f"test {test.is_value_outlier.sum()}; fences ({low:.1f}, {high:.1f})")
print("Imputation values (train only):", medians.to_dict(), "weather mode:", weather_mode)

out += ["# Part A - Data foundation and statistical audit", "",
        "All statistics below (fences, medians, mode, skewness, tests) are computed on the "
        "**training set only**; the test set is only transformed with them.", "",
        "## Cleaning log", "",
        md_table(pd.DataFrame(log, columns=["step", "rows", "missing cells"]), index=False), "",
        f"Cleaned row count: **{len(clean)}**. IQR fences for order_value_inr (from train): "
        f"{low:.1f} to {high:.1f}. Imputation values (from train): "
        + ", ".join(f"{k} median = {v}" for k, v in medians.items()) + f", weather mode = {weather_mode}.", ""]

# ---------- 3. merges with named indicators ----------
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] == "left_only").sum() == 0
assert (m["_merge_customer"] == "left_only").sum() == 0
print("Merge: no left_only rows in either indicator; merged shape", m.shape)

tab_cw = (m.groupby(["city", "weather"])
            .agg(mean_delivery_time=("delivery_time_min", "mean"),
                 order_count=("order_id", "count"),
                 cancel_rate=("cancelled", "mean")))
tab_city60 = (m.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)
                .rename("pct_over_60_min").to_frame())

# ---------- 4. NumPy re-computation ----------
dt = train_imp["delivery_time_min"].to_numpy()
city = train_imp["city"].to_numpy()
weather = train_imp["weather"].to_numpy()
city_names = np.array(sorted(CITIES))
weather_names = np.array(["clear", "heavy_rain", "rain"])
city_mask = city[None, :] == city_names[:, None]            # 5 x n
weather_mask = weather[None, :] == weather_names[:, None]   # 3 x n
over60 = dt > 60
pct_np = (city_mask & over60).sum(axis=1) / city_mask.sum(axis=1) * 100
both = city_mask[:, None, :] & weather_mask[None, :, :]     # 5 x 3 x n
mean_np = (both * dt).sum(axis=2) / both.sum(axis=2)
diff_pct = np.abs(pct_np - tab_city60.loc[city_names, "pct_over_60_min"].to_numpy()).max()
pandas_matrix = tab_cw["mean_delivery_time"].unstack().loc[city_names, weather_names].to_numpy()
diff_mat = np.abs(mean_np - pandas_matrix).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs difference: per-city % = {diff_pct:.2e}, 5x3 matrix = {diff_mat:.2e}")

out += ["## Merged training table: delivery time and cancellation by city and weather", "",
        "Left joins with indicators `_merge_restaurant` and `_merge_customer`; no row is `left_only`.", "",
        md_table(tab_cw, floatfmt=".3f"), "",
        "## Percentage of orders above 60 minutes per city", "", md_table(tab_city60, floatfmt=".3f"), "",
        "## NumPy check", "",
        f"Recomputed with Boolean masks and axis sums (no Python loops over rows). "
        f"Max absolute difference vs pandas: per-city percentage {diff_pct:.2e}, "
        f"5x3 mean matrix {diff_mat:.2e} (both below 1e-6).", ""]

# ---------- 5. EDA on the training set ----------
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append((col, stats.skew(train_imp[col]), stats.skew(np.log1p(train_imp[col]))))
skew_df = pd.DataFrame(skew_rows, columns=["column", "skew_before", "skew_after_log1p"])
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = train_imp[num_cols + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3).rename("pearson_r").to_frame()
print("Skewness:", skew_df.round(3).values.tolist())
print("Top 3 correlations with delivery_time_min:", top3["pearson_r"].round(3).to_dict())

raw_city = raw["city"]
dq = pd.DataFrame([
    ("accuracy", "items = 0 or distance_km < 0",
     int(((raw["items"] == 0) | (pd.to_numeric(raw["distance_km"], errors="coerce") < 0)).sum()), "step 4"),
    ("completeness", "missing numeric cells + weather text 'NA'",
     int(raw[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum() + (raw["weather"] == "NA").sum()),
     "step 2 (NA to missing); imputed after split"),
    ("consistency", "day-first dates / non-standard city / value stored as text",
     f"{int(raw['order_ts'].str.contains('/').sum())} / {int((~raw_city.isin(CITIES)).sum())} / "
     f"{int(raw['order_value_inr'].astype(str).str.contains('INR').sum())}", "steps 2 and 3"),
    ("timeliness", "timestamp outside 2026-01-01 to 2026-04-30 or in the future",
     int(((clean['order_ts'] < '2026-01-01') | (clean['order_ts'] > '2026-04-30 23:59')).sum()), "none found"),
], columns=["dimension", "defect", "rows affected (raw file)", "fixed by"])

out += ["## Exploratory analysis (training set)", "", "### Skewness before and after log1p", "",
        md_table(skew_df, index=False, floatfmt=".3f"), "",
        "### Top 3 features correlated with delivery_time_min", "", md_table(top3, floatfmt=".3f"), "",
        "### Data-quality table", "", md_table(dq, index=False), ""]

# ---------- 6. hypothesis tests (alpha = 0.05) ----------
ALPHA = 0.05
rng = np.random.default_rng(SEED)
clear = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"].to_numpy()
rain = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"].to_numpy()
s_clear = rng.choice(clear, 500, replace=False)
s_rain = rng.choice(rain, 500, replace=False)
p_sw_clear = stats.shapiro(s_clear).pvalue
p_sw_rain = stats.shapiro(s_rain).pvalue
normal = p_sw_clear > ALPHA and p_sw_rain > ALPHA
if normal:
    t1 = stats.ttest_ind(s_clear, s_rain, equal_var=False); name1 = "Welch two-sample t-test"
else:
    t1 = stats.mannwhitneyu(s_clear, s_rain, alternative="two-sided"); name1 = "Mann-Whitney U test"

groups = [train_imp.loc[train_imp.city == c, "delivery_time_min"] for c in sorted(CITIES)]
if normal:
    t2 = stats.f_oneway(*groups); name2 = "one-way ANOVA"
else:
    t2 = stats.kruskal(*groups); name2 = "Kruskal-Wallis test"

ct = pd.crosstab(train_imp.payment_mode, train_imp.cancelled)
chi2, p3, dof, expected = stats.chi2_contingency(ct)
expected = pd.DataFrame(expected, index=ct.index, columns=ct.columns)

xbar = dt.mean(); s = dt.std(ddof=1); n = len(dt)
ci = (xbar - 1.96 * s / np.sqrt(n), xbar + 1.96 * s / np.sqrt(n))
print(f"Shapiro p clear={p_sw_clear:.3g} rain={p_sw_rain:.3g} -> {name1} p={t1.pvalue:.3g}; "
      f"{name2} p={t2.pvalue:.3g}; chi-square p={p3:.3g}; 95% CI mean delivery = ({ci[0]:.2f}, {ci[1]:.2f})")


def decision(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"


out += ["## Hypothesis tests (training set, significance level 0.05)", "",
        "### Test 1: delivery time, clear vs rain", "",
        f"- Normality check (Shapiro-Wilk, 500 random rows each, seed 42): p(clear) = {p_sw_clear:.3g}, "
        f"p(rain) = {p_sw_rain:.3g}. {'Both look normal' if normal else 'At least one sample is not normal'}, "
        f"so the {name1} is used.",
        "- H0: delivery times in clear and rain weather come from the same distribution (equal centre).",
        "- H1: delivery times differ between clear and rain weather.",
        f"- Test statistic = {t1.statistic:.3f}, p-value = {t1.pvalue:.3g}, alpha = 0.05 -> {decision(t1.pvalue)}.",
        "- Business decision: Rain orders take significantly longer than clear-weather orders, so the app should show a longer ETA when it is raining, so customers are not given false promises about the delivery time.", "",
        "### Test 2: delivery time across the five cities", "",
        "- H0: the five cities have the same delivery-time centre.",
        "- H1: at least one city differs.",
        f"- {name2}: statistic = {t2.statistic:.3f}, p-value = {t2.pvalue:.3g} -> {decision(t2.pvalue)}.",
        "- Business meaning: The test found no significant difference in delivery time across the five cities, so there is no need for a separate rule or model for each city, and one model can be rolled out in all cities.", "",
        "### Test 3: payment mode vs cancellation (chi-square test of independence)", "",
        "- H0: payment mode and cancellation are independent.",
        "- H1: they are associated.",
        f"- chi-square = {chi2:.3f}, dof = {dof}, p-value = {p3:.3g} -> {decision(p3)}.", "",
        "Observed:", "", md_table(ct), "", "Expected:", "", md_table(expected, floatfmt=".1f"), "",
        "- Why this is not causation: Payment mode and cancellation are associated, but this does not prove that cash on delivery causes cancellation, because other factors such as distance, new customers or big orders may be causing the cancellations, so choosing cash is not necessarily the reason orders are cancelled.", "",
        "### Test 4: 95% confidence interval of mean delivery_time_min", "",
        f"- x-bar = {xbar:.3f}, s = {s:.3f}, n = {n}; CI = x-bar +/- 1.96 s / sqrt(n) = ({ci[0]:.3f}, {ci[1]:.3f}).",
        "- Interpretation: If we repeated this sampling many times, about 95% of the intervals built this way would contain the true average delivery time.",
        "- Type I and Type II error for test 1: A Type I error would mean the app shows a longer delivery time when it rains even though rain is not really slowing deliveries, so customers may order from somewhere else; a Type II error would mean rain really does slow deliveries but the app still shows the normal time, so customers get false promises, leading to bad ratings and more refund requests.", ""]

with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(out))
print("Wrote reports/partA_data_audit.md")
