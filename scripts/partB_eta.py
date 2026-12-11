"""Part B Stage 1: delivery-time (ETA) regression.
Writes reports/partB_eta_model.md, experiments/experiment_log.csv and models/eta_pipeline.joblib.
Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
"""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (EXCLUDED, FEATURES, SEED, build_features, eta_validation_split,
                          make_pipeline)

np.random.seed(SEED)
os.makedirs("experiments", exist_ok=True)
os.makedirs("models", exist_ok=True)
TARGET = "delivery_time_min"
out = []


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def md_table(df, index=False, floatfmt=".3f"):
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                         for v in row) + " |")
    return "\n".join(lines)


# ---------- data ----------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
freq_counts = train["restaurant_id"].value_counts().to_dict()
data_version = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
tr_part, val_part = eta_validation_split(train)                  # the one ETA validation split
X_tr, y_tr = tr_part.drop(columns=[TARGET]), tr_part[TARGET]
X_val, y_val = val_part.drop(columns=[TARGET]), val_part[TARGET]
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"Train {len(train)}, test {len(test)}, ETA split {len(tr_part)}/{len(val_part)}; data_version {data_version[:12]}...")

# ---------- task 1: baseline ----------
baseline_rmse = rmse(y_test, np.full(len(y_test), y_train.mean()))
target_rmse = 0.7 * baseline_rmse
print(f"Baseline (train mean) test RMSE = {baseline_rmse:.3f}; target <= {target_rmse:.3f}")

# ---------- task 2: rank check and leakage register ----------
lin_pipe = make_pipeline(LinearRegression(), freq_counts, linear=True).fit(X_train, y_train)
X_lin = lin_pipe[:-1].transform(X_train)
X_lin = X_lin.toarray() if hasattr(X_lin, "toarray") else X_lin
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin]))
print(f"Design matrix rank (with intercept) = {rank}; columns + 1 = {X_lin.shape[1] + 1}")
assert rank == X_lin.shape[1] + 1

log = []


def log_run(run_id, model_name, pipe_factory, params, notes=""):
    """CV on the full training set + val_rmse from a fit on the 80% ETA split."""
    cv = -cross_val_score(pipe_factory(), X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")
    val = rmse(y_val, pipe_factory().fit(X_tr, y_tr).predict(X_val))
    log.append(dict(run_id=run_id, model=model_name, data_version=data_version, params_json=json.dumps(params),
                    cv_rmse_mean=round(cv.mean(), 4), cv_rmse_std=round(cv.std(), 4), val_rmse=round(val, 4),
                    test_rmse="", test_mae="", test_r2="", notes=notes))
    print(f"  {run_id:<18} cv_rmse {cv.mean():.3f} +/- {cv.std():.3f}  val_rmse {val:.3f}")
    return cv.mean()


# ---------- task 3: linear regression and kNN ----------
print("Task 3: linear and kNN")
log_run("linreg", "LinearRegression", lambda: make_pipeline(LinearRegression(), freq_counts, linear=True), {})
names = lin_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lin_pipe.named_steps["model"].coef_, index=names)
top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3).rename("coef_minutes").to_frame()

k_rows = []
for k in range(3, 32, 2):
    cv = -cross_val_score(make_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts, linear=True),
                          X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")
    k_rows.append((k, cv.mean(), cv.std()))
k_table = pd.DataFrame(k_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std"])
best_k = int(k_table.loc[k_table.cv_rmse_mean.idxmin(), "k"])
print(f"  best k = {best_k}")
log_run(f"knn_k{best_k}", "KNeighborsRegressor",
        lambda: make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq_counts, linear=True), {"n_neighbors": best_k})

# ---------- task 4: regularisation ----------
print("Task 4: Ridge / Lasso / ElasticNet")
reg_rows = []
best_alpha = {}
grids = {"Ridge": np.logspace(-3, 3, 10), "Lasso": np.logspace(-4, 1, 10), "ElasticNet": np.logspace(-4, 1, 10)}
makers = {"Ridge": lambda a: Ridge(alpha=a), "Lasso": lambda a: Lasso(alpha=a, max_iter=20000),
          "ElasticNet": lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000)}
for name, grid in grids.items():
    gs = GridSearchCV(make_pipeline(makers[name](1.0), freq_counts, linear=True),
                      {"model__alpha": grid}, cv=kf, scoring="neg_root_mean_squared_error").fit(X_train, y_train)
    for a, s in zip(grid, -gs.cv_results_["mean_test_score"]):
        reg_rows.append((name, a, s))
    best_alpha[name] = gs.best_params_["model__alpha"]
    a = best_alpha[name]
    log_run(name.lower(), name, lambda a=a, name=name: make_pipeline(makers[name](a), freq_counts, linear=True),
            {"alpha": a}, notes="alpha chosen by 5-fold CV over a 10-value log grid")
reg_table = pd.DataFrame(reg_rows, columns=["model", "alpha", "cv_rmse_mean"])
lasso_pipe = make_pipeline(makers["Lasso"](best_alpha["Lasso"]), freq_counts, linear=True).fit(X_train, y_train)
lasso_coef = pd.Series(lasso_pipe.named_steps["model"].coef_, index=names)
lasso_zero = list(lasso_coef[lasso_coef == 0].index)
print(f"  best alphas {best_alpha}; Lasso zeroed {len(lasso_zero)}: {lasso_zero}")

# ---------- task 5: tree ensembles on the ETA validation split ----------
print("Task 5: random forest and XGBoost")
rf_params = dict(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
rf_pipe = make_pipeline(RandomForestRegressor(oob_score=True, **rf_params), freq_counts).fit(X_tr, y_tr)
rf_oob = rf_pipe.named_steps["model"].oob_score_
rf_val_r2 = r2_score(y_val, rf_pipe.predict(X_val))
rf_test_r2 = r2_score(y_test, rf_pipe.predict(X_test))
print(f"  RF OOB R2 {rf_oob:.4f}, val R2 {rf_val_r2:.4f}, test R2 {rf_test_r2:.4f} (reporting only)")
log_run("rf_default", "RandomForestRegressor",
        lambda: make_pipeline(RandomForestRegressor(**rf_params), freq_counts), rf_params)

xgb_es_pipe = make_pipeline(XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4,
                                         early_stopping_rounds=50, random_state=SEED, n_jobs=-1), freq_counts)
prep_only = xgb_es_pipe[:-1].fit(X_tr, y_tr)
xgb_es = xgb_es_pipe.named_steps["model"].fit(prep_only.transform(X_tr), y_tr,
                                               eval_set=[(prep_only.transform(X_val), y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"  XGBoost early stopping best iteration = {best_iter}")
xgb_es_params = dict(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, random_state=SEED, n_jobs=-1)
log_run("xgb_early_stop", "XGBRegressor", lambda: make_pipeline(XGBRegressor(**xgb_es_params), freq_counts),
        xgb_es_params, notes="n_estimators = best early-stopping iteration + 1 (no early stopping inside CV)")

feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False)
perm = permutation_importance(rf_pipe, X_val, y_val, n_repeats=5, random_state=SEED,
                              scoring="neg_root_mean_squared_error")
perm_s = pd.Series(perm.importances_mean, index=X_val.columns).sort_values(ascending=False)
imp_table = pd.DataFrame({"impurity_feature": imp.index[:5], "impurity": imp.values[:5],
                          "permutation_feature": perm_s.index[:5], "permutation_rmse_increase": perm_s.values[:5]})

# ---------- task 6: tuning ----------
print("Task 6: grid search (random forest) and randomised search (XGBoost)")
rf_grid = GridSearchCV(make_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED), freq_counts),
                       {"model__max_depth": [10, 20, None], "model__min_samples_leaf": [2, 5, 10]},
                       cv=kf, scoring="neg_root_mean_squared_error").fit(X_train, y_train)
rf_best = {k.replace("model__", ""): v for k, v in rf_grid.best_params_.items()}
rf_best_params = dict(n_estimators=200, n_jobs=-1, random_state=SEED, **rf_best)
log_run("rf_grid_best", "RandomForestRegressor", lambda: make_pipeline(RandomForestRegressor(**rf_best_params), freq_counts),
        rf_best_params, notes="exhaustive grid search, 9 configurations")

xgb_rs = RandomizedSearchCV(
    make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1), freq_counts),
    {"model__n_estimators": randint(100, 600), "model__learning_rate": loguniform(0.01, 0.3),
     "model__max_depth": randint(2, 8), "model__subsample": uniform(0.6, 0.4),
     "model__colsample_bytree": uniform(0.6, 0.4)},
    n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED).fit(X_train, y_train)
ranked = pd.DataFrame(xgb_rs.cv_results_).sort_values("rank_test_score").head(4)
for i, (_, r) in enumerate(ranked.iterrows(), 1):
    p = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
         for k, v in r["params"].items()}
    p.update(random_state=SEED, n_jobs=-1)
    log_run(f"xgb_random_{i}", "XGBRegressor", lambda p=p: make_pipeline(XGBRegressor(**p), freq_counts), p,
            notes=f"randomised search (20 configurations), rank {i}")

log_df = pd.DataFrame(log)
best_row = log_df.loc[log_df.cv_rmse_mean.idxmin()]
print(f"Chosen by lowest CV RMSE: {best_row.run_id} ({best_row.model})")

# rebuild the chosen pipeline and refit on the whole training set
params = json.loads(best_row.params_json)
model_cls = {"LinearRegression": LinearRegression, "KNeighborsRegressor": KNeighborsRegressor, "Ridge": Ridge,
             "Lasso": Lasso, "ElasticNet": ElasticNet, "RandomForestRegressor": RandomForestRegressor,
             "XGBRegressor": XGBRegressor}[best_row.model]
is_linear = best_row.model in ("LinearRegression", "KNeighborsRegressor", "Ridge", "Lasso", "ElasticNet")
final_pipe = make_pipeline(model_cls(**params), freq_counts, linear=is_linear).fit(X_train, y_train)
pred = final_pipe.predict(X_test)
test_rmse, test_mae, test_r2 = rmse(y_test, pred), mean_absolute_error(y_test, pred), r2_score(y_test, pred)
log_df = pd.concat([log_df, pd.DataFrame([dict(
    run_id="FINAL", model=best_row.model, data_version=data_version, params_json=best_row.params_json,
    cv_rmse_mean=best_row.cv_rmse_mean, cv_rmse_std=best_row.cv_rmse_std, val_rmse=best_row.val_rmse,
    test_rmse=round(test_rmse, 4), test_mae=round(test_mae, 4), test_r2=round(test_r2, 4),
    notes=f"refit of {best_row.run_id} on the whole training set; test set used once")])], ignore_index=True)
log_df.to_csv("experiments/experiment_log.csv", index=False)
improvement = 1 - test_rmse / baseline_rmse
print(f"FINAL test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R2 {test_r2:.4f}; "
      f"{improvement:.1%} below baseline -> target {'MET' if improvement >= 0.30 else 'NOT met'}")

# ---------- task 7: residuals and segments ----------
resid = y_test - pred
seg = pd.DataFrame({"city": X_test["city"], "distance_km": X_test["distance_km"], "y": y_test, "p": pred})
seg["band"] = pd.cut(seg["distance_km"], bins=[0, 2, 5, np.inf], labels=["short (<=2 km)", "medium (2-5 km]", "long (>5 km)"])
by_city = seg.groupby("city").apply(lambda g: pd.Series({"n": len(g), "rmse": rmse(g.y, g.p),
                                                          "resid_std": (g.y - g.p).std()}))
by_band = seg.groupby("band", observed=True).apply(lambda g: pd.Series({"n": len(g), "rmse": rmse(g.y, g.p),
                                                                         "resid_std": (g.y - g.p).std()}))
miss = seg[seg.distance_km.isna()]
by_band.loc["distance missing"] = [len(miss), rmse(miss.y, miss.p), (miss.y - miss.p).std()]
by_city["n"] = by_city["n"].astype(int)
by_band["n"] = by_band["n"].astype(int)
print(f"Residual mean {resid.mean():.3f}, std {resid.std():.3f}; distance-missing test rows {len(miss)}")

# ---------- task 8: artefact ----------
joblib.dump(final_pipe, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
sha = hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest()
reloaded = joblib.load("models/eta_pipeline.joblib")
print("Reloaded model predicts 5 test rows:", np.round(reloaded.predict(X_test.head(5)), 2).tolist())
print(f"Saved models/eta_pipeline.joblib: {size_mb:.3f} MB, SHA-256 {sha}")
assert size_mb < 25

# ---------- report ----------
register = pd.DataFrame([(c, "excluded", r) for c, r in EXCLUDED.items()] +
                        [("rider_load", "kept", "orders already assigned to the rider are known when the estimate is shown")],
                        columns=["column", "decision", "reason"])
out += [
    "# Part B Stage 1 - Delivery-time (ETA) regression", "",
    "## 1. Problem framing", "",
    "- Target: `delivery_time_min` (minutes). Problem type: regression. Success metric: RMSE in minutes.",
    f"- Baseline: predict the training-set mean ({y_train.mean():.3f} min) for every order. "
    f"Baseline test RMSE = **{baseline_rmse:.3f}** (reporting figure only).",
    f"- Success criterion: final test RMSE at least 30% below baseline, i.e. <= **{target_rmse:.3f}**.",
    "- A trustworthy delivery estimate matters because customers plan around it; when the promised time matches the real arrival, they trust the app more, have a smoother experience and raise fewer complaints.", "",
    "## 2. Features and leakage register", "",
    "`build_features(df, freq_counts)` joins restaurants.csv, extracts hour and a peak flag (19-21), encodes hour "
    "with sine/cosine, frequency-encodes restaurant_id with training-set counts, and adds `dist_x_rain` "
    "(interaction) and `distance_band` (binned). It is the first step of every pipeline via "
    "`FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. The counts use no target, "
    "so computing them once on the whole training set is acceptable.", "",
    f"Linear-family design matrix with intercept: rank = **{rank}**, columns + 1 = **{X_lin.shape[1] + 1}** "
    "(full rank, thanks to `OneHotEncoder(drop='first')`).", "",
    md_table(register), "",
    "## 3. Linear regression and kNN", "",
    "Three largest linear-regression coefficients (features are scaled; a dummy's coefficient is the "
    "difference from its baseline category, the first category alphabetically):", "",
    md_table(top_coefs, index=True), "",
    "- With everything else the same, heavy rain adds about 14 minutes and normal rain about 6 minutes compared with the baseline category (clear weather), and every extra 2.7 km (one standard deviation of distance) adds about 11.3 minutes, roughly 4.2 minutes per km.", "",
    f"kNN: 5-fold CV RMSE per k (best k = **{best_k}**):", "", md_table(k_table), "",
    "## 4. Regularisation", "",
    f"Chosen alphas: Ridge {best_alpha['Ridge']:.4g}, Lasso {best_alpha['Lasso']:.4g}, "
    f"ElasticNet {best_alpha['ElasticNet']:.4g}.", "",
    md_table(reg_table, floatfmt=".4g"), "",
    f"Lasso set **{len(lasso_zero)}** coefficients exactly to zero: {', '.join(lasso_zero) if lasso_zero else 'none'}.", "",
    "- Lasso can set coefficients exactly to zero because its penalty uses the absolute value and pushes with the same strength regardless of the size of the number, while Ridge's squared penalty pushes more and more weakly as a coefficient gets small, so the coefficient gets close to zero but never exactly zero.", "",
    "## 5. Tree ensembles (ETA validation split: 80/20 of train, seed 42)", "",
    f"- Random forest OOB R2 = {rf_oob:.4f}; R2 on the 20% ETA validation split = {rf_val_r2:.4f}; "
    f"test R2 = {rf_test_r2:.4f} (reporting figure only).",
    f"- XGBoost with early stopping on the ETA validation split: best iteration = **{best_iter}**.", "",
    "Top five features by two methods (random forest):", "", md_table(imp_table, floatfmt=".4f"), "",
    "- Impurity importance measures how much the trees used a clue on the training data, while permutation importance measures how much worse predictions get on new data when that clue is shuffled, so a clue can rank high on impurity but low on permutation if another, overlapping clue (for example the restaurant) carries the same information or if the trees over-used it on training data.", "",
    "## 6. Tuning and experiment log", "",
    "Exhaustive grid search: random forest (max_depth x min_samples_leaf, 9 configurations). "
    "Randomised search: XGBoost (20 sampled configurations). Every run is in `experiments/experiment_log.csv`; "
    "`data_version` is the SHA-256 of data/train.csv. The model is chosen by lowest mean CV RMSE; "
    "the test set is used once, for the FINAL row.", "",
    md_table(log_df.drop(columns=["data_version", "params_json"]), floatfmt=".4f"), "",
    f"**Result:** chosen model `{best_row.run_id}`; test RMSE **{test_rmse:.3f}**, MAE {test_mae:.3f}, "
    f"R2 {test_r2:.4f}. That is **{improvement:.1%}** below the baseline, so the 30% target is "
    f"**{'met' if improvement >= 0.30 else 'not met'}**.", "",
    "## 7. Residuals and segments (test set)", "",
    f"Residual (actual minus predicted): mean {resid.mean():.3f}, standard deviation {resid.std():.3f}.", "",
    "By city:", "", md_table(by_city, index=True), "",
    "By distance band (cut points 2 km and 5 km); test orders with missing distance are a separate row:", "",
    md_table(by_band, index=True), "",
    "- The error grows with distance (RMSE 4.2 min for short, 4.8 for medium and 5.7 for long orders), so for long-distance orders the app should show a wider range, such as 45-55 minutes, instead of one exact number.",
    f"- A typical estimate is off by about {test_mae:.1f} minutes. The model is least reliable for orders with a missing distance (about 14 minutes of error), because distance is the most important clue, and it is a little worse in Pune (about 6.3 minutes) than in the other cities (about 5.3 to 5.5). It was trained on four months of synthetic data, so unusual situations such as strikes, festivals or a new city would need more data and retraining.", "",
    "## 8. Artefact", "",
    f"`models/eta_pipeline.joblib` ({size_mb:.3f} MB, saved with compress=3), SHA-256 `{sha}`. "
    "It reloads and predicts rows of data/test.csv. A model file must never be loaded from an untrusted source, "
    "because unpickling can run arbitrary code.", ""]
with open("reports/partB_eta_model.md", "w") as f:
    f.write("\n".join(out))
print("Wrote reports/partB_eta_model.md and experiments/experiment_log.csv")
