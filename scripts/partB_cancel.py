"""Part B Stage 2: cancellation-risk classifier (rare positive class, business costs).
Writes reports/partB_cancel_risk.md, models/cancel_pipeline.joblib and models/cancel_threshold.json.
Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import SEED, build_features, make_pipeline, make_preprocessor

np.random.seed(SEED)
os.makedirs("models", exist_ok=True)
TARGET = "cancelled"
COST_FN, COST_FP = 120, 15          # INR: missed cancellation vs unnecessary confirmation call
out = []


def md_table(df, index=False, floatfmt=".4f"):
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                         for v in row) + " |")
    return "\n".join(lines)


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
freq_counts = train["restaurant_id"].value_counts().to_dict()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
pos_rate = y_train.mean()

# ---------- task 9: framing and imbalance ----------
counts = pd.DataFrame({"train": y_train.value_counts().sort_index(), "test": y_test.value_counts().sort_index()})
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_acc = accuracy_score(y_test, dummy.predict(X_test))
noskill_prauc = y_test.mean()
print(f"Positive rate train {pos_rate:.4f}; dummy accuracy {dummy_acc:.4f}; no-skill PR-AUC {noskill_prauc:.4f}")

# ---------- task 10: leakage demonstration ----------
leak_cols = ["refund_issued", "delivery_time_min"]
leak_model = LogisticRegression(max_iter=1000).fit(X_train[leak_cols], y_train)
leak_auc = roc_auc_score(y_test, leak_model.predict_proba(X_test[leak_cols])[:, 1])
print(f"Leaky logistic regression (refund_issued + delivery_time_min) test ROC-AUC = {leak_auc:.4f}")

# ---------- task 11: logistic regression ----------
def eval_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return pred, confusion_matrix(y, pred, labels=[0, 1])


lr = make_pipeline(LogisticRegression(max_iter=1000), freq_counts, linear=True).fit(X_train, y_train)
lr_proba = lr.predict_proba(X_test)[:, 1]
lr_pred, lr_cm = eval_at(y_test, lr_proba, 0.5)
tn, fp, fn, tp = lr_cm.ravel()
p_hand = tp / (tp + fp) if (tp + fp) else 0.0
r_hand = tp / (tp + fn)
f1_hand = 2 * p_hand * r_hand / (p_hand + r_hand) if (p_hand + r_hand) else 0.0
assert abs(p_hand - precision_score(y_test, lr_pred, zero_division=0)) < 1e-12
assert abs(r_hand - recall_score(y_test, lr_pred)) < 1e-12
assert abs(f1_hand - f1_score(y_test, lr_pred)) < 1e-12
print(f"Default LR @0.5: precision {p_hand:.4f}, recall {r_hand:.4f}, F1 {f1_hand:.4f} (hand = library: OK)")
five = pd.DataFrame({"order_id": X_test["order_id"].values[:5], "proba_cancel": lr_proba[:5],
                     "predicted_class": lr_pred[:5], "actual": y_test.values[:5]})

lrw = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq_counts, linear=True).fit(X_train, y_train)
lrw_pred, lrw_cm = eval_at(y_test, lrw.predict_proba(X_test)[:, 1], 0.5)
lr_metrics = pd.DataFrame([
    ("default", precision_score(y_test, lr_pred, zero_division=0), recall_score(y_test, lr_pred), f1_score(y_test, lr_pred), str(lr_cm.tolist())),
    ("class_weight=balanced", precision_score(y_test, lrw_pred), recall_score(y_test, lrw_pred), f1_score(y_test, lrw_pred), str(lrw_cm.tolist())),
], columns=["logistic regression", "precision", "recall", "F1", "confusion [[TN, FP], [FN, TP]]"])
print("Balanced LR @0.5: precision {:.4f}, recall {:.4f}".format(precision_score(y_test, lrw_pred), recall_score(y_test, lrw_pred)))

# ---------- task 12: five approaches, same stratified folds ----------
spw = float((y_train == 0).sum() / (y_train == 1).sum())


def smote_pipe():
    return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=SEED)),            # runs only when fitting = only on training folds
        ("model", LogisticRegression(max_iter=1000)),
    ])


approaches = {
    "a_logreg_default": lambda: make_pipeline(LogisticRegression(max_iter=1000), freq_counts, linear=True),
    "b_logreg_class_weight": lambda: make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq_counts, linear=True),
    "c_logreg_smote": smote_pipe,
    "d_random_forest_class_weight": lambda: make_pipeline(RandomForestClassifier(
        n_estimators=200, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=SEED), freq_counts),
    "e_xgboost_scale_pos_weight": lambda: make_pipeline(XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, scale_pos_weight=spw, random_state=SEED, n_jobs=-1), freq_counts),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, factory in approaches.items():
    cv = cross_validate(factory(), X_train, y_train, cv=skf, scoring=scoring)
    rows.append(dict(approach=name, precision=cv["test_precision"].mean(), recall=cv["test_recall"].mean(),
                     f1=cv["test_f1"].mean(), pr_auc=cv["test_pr_auc"].mean(), pr_auc_std=cv["test_pr_auc"].std(),
                     roc_auc=cv["test_roc_auc"].mean()))
    print(f"  {name:<30} PR-AUC {rows[-1]['pr_auc']:.4f} +/- {rows[-1]['pr_auc_std']:.4f}  ROC-AUC {rows[-1]['roc_auc']:.4f}")
cmp_df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = cmp_df.loc[0, "approach"]
gap = cmp_df.loc[0, "pr_auc"] - cmp_df.loc[1, "pr_auc"]
near_tie = gap < cmp_df.loc[0, "pr_auc_std"]
print(f"Best by mean CV PR-AUC: {best_name} (gap to 2nd {gap:.4f}; near-tie: {near_tie})")

# ---------- task 13: decision tree and pruning ----------
full_tree = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts).fit(X_train, y_train)
pruned = make_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED),
                       freq_counts).fit(X_train, y_train)
tree_rows = []
for name, m in [("full depth", full_tree), ("pruned (max_depth=4, min_samples_leaf=50)", pruned)]:
    tr_ap = average_precision_score(y_train, m.predict_proba(X_train)[:, 1])
    te_ap = average_precision_score(y_test, m.predict_proba(X_test)[:, 1])
    tree_rows.append((name, tr_ap, te_ap, tr_ap - te_ap))
tree_df = pd.DataFrame(tree_rows, columns=["tree", "train PR-AUC", "test PR-AUC", "gap"])
p1 = y_train.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = full_tree.named_steps["model"].tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Root Gini by hand {gini_hand:.10f} = library {gini_lib:.10f}")
rules = export_text(pruned.named_steps["model"], feature_names=list(pruned.named_steps["prep"].get_feature_names_out()),
                    max_depth=4)

# ---------- task 14: threshold by business cost (training out-of-fold) ----------
chosen = approaches[best_name]
oof = cross_val_predict(chosen(), X_train, y_train, cv=skf, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame({"threshold": thresholds,
                      "cost_per_1000": [cost_per_1000(y_train, (oof >= t).astype(int)) for t in thresholds]})
best_thr = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
final = chosen().fit(X_train, y_train)
test_proba = final.predict_proba(X_test)[:, 1]
thr_rows = []
for t in (best_thr, 0.5):
    pred = (test_proba >= t).astype(int)
    thr_rows.append((t, cost_per_1000(y_test, pred), recall_score(y_test, pred), precision_score(y_test, pred, zero_division=0),
                     str(confusion_matrix(y_test, pred).tolist())))
thr_df = pd.DataFrame(thr_rows, columns=["threshold", "cost INR per 1,000 orders", "recall", "precision", "confusion [[TN, FP], [FN, TP]]"])
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_thr, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP}, f, indent=1)
print(f"Chosen threshold (train OOF) = {best_thr}; test cost at it = {thr_rows[0][1]:.1f}, at 0.5 = {thr_rows[1][1]:.1f} INR/1000")

# ---------- task 15: SHAP on the XGBoost model ----------
xgb_pipe = final if best_name.startswith("e_") else approaches["e_xgboost_scale_pos_weight"]().fit(X_train, y_train)
Xt = xgb_pipe[:-1].transform(X_test)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
fnames = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
xgb = xgb_pipe.named_steps["model"]
explainer = shap.TreeExplainer(xgb)
sv = explainer.shap_values(Xt)
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb.predict(Xt, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=fnames).sort_values(ascending=False).head(5).rename("mean_abs_shap").to_frame()
risk = xgb_pipe.predict_proba(X_test)[:, 1]
order = np.argsort(risk)
picks = {"highest risk": order[-1], "near median": order[len(order) // 2], "lowest risk": order[0]}
local_lines = []
for label, i in picks.items():
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    top = pd.Series(sv[i], index=fnames).reindex(pd.Series(sv[i], index=fnames).abs().sort_values(ascending=False).index).head(3)
    local_lines.append(f"- **{label}** (order {X_test['order_id'].iloc[i]}, P(cancel) = {risk[i]:.3f}): base value {base:.3f}; "
                       + "; ".join(f"{k} {v:+.3f}" for k, v in top.items())
                       + f"; base + sum of SHAP = {base + sv[i].sum():.4f} = raw margin {margin[i]:.4f}.")
print("SHAP additivity holds for 3 orders; top global features:", list(glob.index))

# ---------- task 16: save ----------
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
print(f"Saved models/cancel_pipeline.joblib ({os.path.getsize('models/cancel_pipeline.joblib') / 1e6:.3f} MB) "
      "and models/cancel_threshold.json")

# ---------- report ----------
out += [
    "# Part B Stage 2 - Cancellation-risk classifier", "",
    f"Business costs: a missed cancellation (false negative) costs INR {COST_FN}; an unnecessary confirmation call "
    f"(false positive) costs INR {COST_FP}. Same Part A split and Stage 1 preprocessing (leak-free features; "
    "drop='first' for logistic regression; full one-hot for trees).", "",
    "## 9. Framing and imbalance", "",
    "Positive class: `cancelled = 1`.", "", md_table(counts, index=True, floatfmt=".0f"), "",
    f"- 'Never cancelled' dummy accuracy on test: **{dummy_acc:.4f}**. No-skill PR-AUC (positive rate): **{noskill_prauc:.4f}**.",
    "- Accuracy is misleading because the 'never cancelled' model gets 93.4% accuracy but catches zero cancellations, and ROC-AUC also looks good because it rewards correctly handling the huge pile of normal orders, even when most alarms are false positives. PR-AUC is preferred because it only looks at the rare cancelled orders and our alarms (precision and recall), so it shows how useful the model really is for catching cancellations.", "",
    "## 10. Leakage audit", "",
    f"A logistic regression on only `refund_issued` and `delivery_time_min` reaches test ROC-AUC **{leak_auc:.4f}** "
    "(reporting figure). Both columns are only known after the order outcome, so they are removed; "
    "everything below uses the leak-free feature set.", "",
    "| column | decision | reason |", "|---|---|---|",
    "| refund_issued | excluded | recorded after the order outcome; almost a copy of the label |",
    "| delivery_time_min | excluded | only known after delivery, which happens after any cancellation decision |",
    "| prep_time_min | excluded | actual kitchen time, only known after cooking (same decision as Stage 1) |",
    "| rider_load | kept | known when the order is placed and the risk is scored (same decision as Stage 1) |", "",
    "## 11. Logistic regression (test set, threshold 0.5)", "",
    md_table(lr_metrics), "",
    "Five test orders, predicted probability vs predicted class (default model):", "", md_table(five), "",
    f"Hand-computed from the confusion matrix (TP={tp}, FP={fp}, FN={fn}): precision {p_hand:.4f}, recall {r_hand:.4f}, "
    f"F1 {f1_hand:.4f}; asserted equal to the scikit-learn values.", "",
    "## 12. Five approaches, stratified 5-fold CV (shuffle, seed 42, same folds)", "",
    "SMOTE runs inside an `imblearn.pipeline.Pipeline`, so it oversamples only the training folds; "
    "validation folds and the test set are never oversampled.", "",
    md_table(cmp_df), "",
    f"Chosen by mean CV PR-AUC: **{best_name}**. Gap to the second-best = {gap:.4f}, "
    + ("smaller than one fold standard deviation, so this is a near-tie; the stated criterion still decides."
       if near_tie else "larger than one fold standard deviation."), "",
    "## 13. Decision tree and pruning", "", md_table(tree_df), "",
    f"Root Gini impurity by hand: 1 - ({p1:.4f}^2 + {1 - p1:.4f}^2) = {gini_hand:.10f}; library {gini_lib:.10f} (asserted equal).", "",
    "Pruned tree rules (depth <= 4):", "", "```", rules.strip(), "```", "",
    "## 14. Threshold chosen by business cost", "",
    "Thresholds 0.05 to 0.95 (step 0.01) swept on **training out-of-fold** probabilities of the chosen model; "
    "cost = (120 x FN + 15 x FP) / orders x 1,000.", "",
    md_table(sweep.iloc[::5], floatfmt=".2f"), "",
    f"Lowest-cost threshold: **{best_thr}** (saved to models/cancel_threshold.json). Applied once to the test set:", "",
    md_table(thr_df, floatfmt=".4f"), "",
    "## 15. SHAP explanation (XGBoost, tree explainer)", "",
    "Global importance (mean absolute SHAP value, log-odds):", "", md_table(glob, index=True), "",
    *local_lines, "",
    "- Order 107570 is very likely to be cancelled (about 95%) because it is a long-distance order placed in heavy rain and paid by cash on delivery, which all push the risk up. Order 101224 has a medium risk of about 27%: the rider has few other orders and the order value is low, which lower the risk, and the only factor raising it is that the restaurant usually takes longer to cook. Order 104266 is very unlikely to be cancelled because the restaurant cooks fast, the rider is not busy and a promo code was used, which all bring the risk down.", "",
    "## 16. Saved artefacts", "",
    "`models/cancel_pipeline.joblib` (build_features is its first step) and `models/cancel_threshold.json`.", ""]
with open("reports/partB_cancel_risk.md", "w") as f:
    f.write("\n".join(out))
print("Wrote reports/partB_cancel_risk.md")
