# Part B Stage 3 - Neural-network challenger (PyTorch)

Same training and test files and the same fitted preprocessing as Stage 2 (taken from the saved Stage 2 pipeline, converted to dense arrays). 20% of the training set is held out as a validation set (stratified, seed 42).

## 17. Architecture

Input 34 -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit). Linear layers use He (Kaiming) initialisation.

Parameter count by formula: (34x64+64) + (64x32+32) + (32x1+1) + 2x64 + 2x32 = **4545**; by `sum(p.numel())` = **4545** (asserted equal).

## 18-19. Loss, optimiser and training loop

`BCEWithLogitsLoss` with pos_weight = 14.277 (negatives / positives) and Adam (lr 0.001). Mini-batches of 256, shuffled. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. Validation runs under `torch.no_grad()`.

## 20. Scheduler and early stopping

ReduceLROnPlateau (factor 0.5, patience 3) on validation PR-AUC; early stopping with patience 8, cap 60 epochs. Training stopped after epoch **14**; best epoch **6** (val PR-AUC 0.2770). Best weights saved to models/cancel_mlp.pt, reloaded into a new model: max logit difference 0.00e+00 (< 1e-6).

| epoch | train_loss | val_pr_auc | learning_rate |
|---|---|---|---|
| 1 | 1.38044 | 0.14806 | 0.00100 |
| 2 | 1.19835 | 0.19359 | 0.00100 |
| 3 | 1.11683 | 0.25441 | 0.00100 |
| 4 | 1.07107 | 0.27064 | 0.00100 |
| 5 | 1.03090 | 0.27455 | 0.00100 |
| 6 | 1.00229 | 0.27697 | 0.00100 |
| 7 | 0.97274 | 0.26668 | 0.00100 |
| 8 | 0.95702 | 0.26994 | 0.00100 |
| 9 | 0.93524 | 0.27146 | 0.00100 |
| 10 | 0.92232 | 0.27509 | 0.00100 |
| 11 | 0.90744 | 0.26890 | 0.00050 |
| 12 | 0.89477 | 0.26635 | 0.00050 |
| 13 | 0.88105 | 0.26333 | 0.00050 |
| 14 | 0.87772 | 0.27027 | 0.00050 |

## 21. Comparison on the test set

Each model uses a threshold chosen by business cost on training data only (Stage 2: out-of-fold; network: validation set), never on the test set.

| model | threshold | PR-AUC | recall | precision | cost INR per 1,000 |
|---|---|---|---|---|---|
| Stage 2 model (XGBoost) | 0.6100 | 0.3155 | 0.5541 | 0.2320 | 5317.7258 |
| Neural network (MLP) | 0.5700 | 0.2561 | 0.6306 | 0.1793 | 5750.4181 |

- I recommend serving the XGBoost model from Stage 2. It ranks risky orders better, with a test PR-AUC of 0.316 compared with 0.256 for the neural network. The network catches slightly more cancellations (recall 63% vs 55%), but it pays for this with more false alarms (precision 18% vs 23%). XGBoost is also easier to explain, because SHAP shows the reasons behind every prediction, while the network's 4,545 weights are hard to interpret. Finally, XGBoost is cheaper to run: it costs about INR 5,318 per 1,000 orders against INR 5,750 for the network, saving about INR 433 per 1,000 orders.
