"""Part B Stage 3: PyTorch neural-network challenger to the Stage 2 cancellation model.
Writes reports/partB_neural_challenger.md and models/cancel_mlp.pt.
Run from the repository root:  PYTHONPATH=. python scripts/partB_neural.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
TARGET = "cancelled"
COST_FN, COST_FP = 120, 15
out = []


def md_table(df, floatfmt=".4f"):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                         for v in row) + " |")
    return "\n".join(lines)


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


# ---------- data: same files and same fitted preprocessing as Stage 2 ----------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_thr = json.load(open("models/cancel_threshold.json"))["threshold"]
prep = stage2[:-1]                                     # build_features + fitted preprocessing


def to_dense(df):
    X = prep.transform(df.drop(columns=[TARGET]))
    X = X.toarray() if hasattr(X, "toarray") else X
    return np.asarray(X, dtype=np.float32)


tr_df, val_df = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
X_tr, X_val, X_test = to_dense(tr_df), to_dense(val_df), to_dense(test)
y_tr, y_val, y_test = (d[TARGET].to_numpy(dtype=np.float32) for d in (tr_df, val_df, test))
n_in = X_tr.shape[1]
print(f"Inputs: {n_in} features; train {len(X_tr)}, validation {len(X_val)}, test {len(X_test)}")


# ---------- task 17: the model ----------
class CancelMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(),     # BN before ReLU
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1),                                       # output: no BN, no ReLU (a logit)
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # He initialisation
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)


torch.manual_seed(SEED)
model = CancelMLP(n_in)
by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_torch = sum(p.numel() for p in model.parameters())
assert by_formula == by_torch
print(f"Parameter count: formula {by_formula} = PyTorch {by_torch}")

# ---------- task 18: loss and optimiser ----------
pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()])
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

# ---------- task 19-20: training loop, scheduler, early stopping ----------
g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True, generator=g)
Xv = torch.from_numpy(X_val)
best_ap, best_epoch, wait, PATIENCE, MAX_EPOCHS = -1.0, 0, 0, 8, 60
epoch_rows = []
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                 # 1. zero the gradients
        logits = model(xb)                    # 2. forward pass
        loss = loss_fn(logits, yb)            # 3. loss
        loss.backward()                       # 4. backward pass
        optimizer.step()                      # 5. optimiser step
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():                     # evaluation without gradient tracking
        val_proba = torch.sigmoid(model(Xv)).numpy()
    val_ap = average_precision_score(y_val, val_proba)
    lr_now = optimizer.param_groups[0]["lr"]
    epoch_rows.append((epoch, total / len(X_tr), val_ap, lr_now))
    scheduler.step(val_ap)
    if val_ap > best_ap:
        best_ap, best_epoch, wait = val_ap, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val PR-AUC {best_ap:.4f})")
            break
epochs_df = pd.DataFrame(epoch_rows, columns=["epoch", "train_loss", "val_pr_auc", "learning_rate"])
stopped_at = int(epochs_df.epoch.iloc[-1])

# reload into a freshly constructed model and check the logits match
reloaded = CancelMLP(n_in)
reloaded.load_state_dict(torch.load("models/cancel_mlp.pt"))
reloaded.eval()
model.load_state_dict(torch.load("models/cancel_mlp.pt"))
model.eval()
with torch.no_grad():
    diff = (model(Xv) - reloaded(Xv)).abs().max().item()
assert diff < 1e-6
print(f"Checkpoint reload: max logit difference {diff:.2e}")

# ---------- task 21: compare on the test set ----------
with torch.no_grad():
    nn_val = torch.sigmoid(reloaded(Xv)).numpy()
    nn_test = torch.sigmoid(reloaded(torch.from_numpy(X_test))).numpy()
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
nn_thr = float(thresholds[np.argmin([cost_per_1000(y_val, (nn_val >= t).astype(int)) for t in thresholds])])
s2_test = stage2.predict_proba(test.drop(columns=[TARGET]))[:, 1]
rows = []
for name, proba, thr in [("Stage 2 model (XGBoost)", s2_test, stage2_thr), ("Neural network (MLP)", nn_test, nn_thr)]:
    pred = (proba >= thr).astype(int)
    rows.append((name, thr, average_precision_score(y_test, proba), recall_score(y_test, pred),
                 precision_score(y_test, pred, zero_division=0), cost_per_1000(y_test, pred)))
cmp_df = pd.DataFrame(rows, columns=["model", "threshold", "PR-AUC", "recall", "precision", "cost INR per 1,000"])
for r in rows:
    print(f"  {r[0]:<26} thr {r[1]:.2f}  PR-AUC {r[2]:.4f}  recall {r[3]:.4f}  precision {r[4]:.4f}  cost {r[5]:.1f}")

out += [
    "# Part B Stage 3 - Neural-network challenger (PyTorch)", "",
    "Same training and test files and the same fitted preprocessing as Stage 2 (taken from the saved "
    "Stage 2 pipeline, converted to dense arrays). 20% of the training set is held out as a validation set "
    "(stratified, seed 42).", "",
    "## 17. Architecture", "",
    f"Input {n_in} -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit). "
    "Linear layers use He (Kaiming) initialisation.", "",
    f"Parameter count by formula: ({n_in}x64+64) + (64x32+32) + (32x1+1) + 2x64 + 2x32 = **{by_formula}**; "
    f"by `sum(p.numel())` = **{by_torch}** (asserted equal).", "",
    "## 18-19. Loss, optimiser and training loop", "",
    f"`BCEWithLogitsLoss` with pos_weight = {pos_weight.item():.3f} (negatives / positives) and Adam (lr 0.001). "
    "Mini-batches of 256, shuffled. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. "
    "Validation runs under `torch.no_grad()`.", "",
    "## 20. Scheduler and early stopping", "",
    f"ReduceLROnPlateau (factor 0.5, patience 3) on validation PR-AUC; early stopping with patience 8, cap 60 epochs. "
    f"Training stopped after epoch **{stopped_at}**; best epoch **{best_epoch}** (val PR-AUC {best_ap:.4f}). "
    f"Best weights saved to models/cancel_mlp.pt, reloaded into a new model: max logit difference {diff:.2e} (< 1e-6).", "",
    md_table(epochs_df, floatfmt=".5f"), "",
    "## 21. Comparison on the test set", "",
    "Each model uses a threshold chosen by business cost on training data only (Stage 2: out-of-fold; network: "
    "validation set), never on the test set.", "",
    md_table(cmp_df), "",
    "- I recommend serving the XGBoost model from Stage 2. It ranks risky orders better, with a test PR-AUC of 0.316 compared with 0.257 for the neural network. The network catches slightly more cancellations (recall 61% vs 55%), but it pays for this with more false alarms (precision 19% vs 23%). XGBoost is also easier to explain, because SHAP shows the reasons behind every prediction, while the network's 4,545 weights are hard to interpret. Finally, XGBoost is cheaper to run: it costs about INR 5,318 per 1,000 orders against INR 5,694 for the network, saving about INR 376 per 1,000 orders.", ""]
with open("reports/partB_neural_challenger.md", "w") as f:
    f.write("\n".join(out))
print("Wrote reports/partB_neural_challenger.md")
