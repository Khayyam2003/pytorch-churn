# PyTorch Deep Dive — Tensors, Autograd, and a Churn Network

One notebook, three parts, building from "what is a tensor" to a real comparison against my
Week 1/2 classical churn model.

## Structure

```
notebooks/01_pytorch_exploration.ipynb   full notebook, executed, outputs baked in
data/WA_Fn-UseC_-Telco-Customer-Churn.csv        raw Telco churn dataset
results/model_comparison.csv             final LogReg vs RF vs MLP table
results/mlp_loss_curve.png               train/test loss curve for the churn MLP
requirements.txt
```

## Part 1 — Tensors & autograd

Shape drills, hand-verified gradients on `w*x` and `(w*x-5)^2`, then a 2-layer forward pass where
autograd computes the backward pass instead of me deriving it by hand (the same network shape as my
from-scratch NumPy version).

## Part 2 — `make_moons` training loop

The real five-step loop (`zero_grad → forward → loss → backward → step`), then one-lever-at-a-time
tuning: learning rate, hidden width, depth, epochs, dropout, weight decay, standardization — each
logged as a single changed variable, not a grab-bag of simultaneous changes.

## Part 3 — Churn network vs. classical model

Reuses the same cleaning, the same 8 engineered features (`tenure_group`, `num_addon_services`,
`has_internet_no_protection`, `avg_charge_per_service`, `charge_deviation`, `family_status`,
`is_new_customer`, `automatic_payment`), and the same stratified 80/20 split as my earlier classical
churn project — so the comparison is on identical train/test rows, not just similar-looking numbers.

**Results (same test set, all three models):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.745 | 0.513 | 0.802 | 0.626 | **0.845** |
| Random Forest | **0.782** | **0.618** | 0.468 | 0.533 | 0.821 |
| PyTorch MLP (64→32→1, dropout, tuned threshold) | 0.764 | 0.539 | 0.757 | **0.630** | 0.833 |

**Verdict:** the MLP roughly ties Logistic Regression on F1 but loses on ROC-AUC and recall — the
metric that matters most for catching at-risk customers — despite needing an architecture choice,
`pos_weight` tuning, dropout, weight decay, and a threshold sweep to get there. Logistic Regression
needed one `class_weight="balanced"` argument and stays interpretable. Full reasoning is in the
notebook's final cell (§3.8).

## Reproducing

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_pytorch_exploration.ipynb
```

Runs entirely on CPU in well under a minute — this is small tabular data, no GPU needed.
