"""
Part 1: Multinomial (Softmax) Logistic Regression (multi-class)

Run: python3 anisai/softmax_logistic.py
"""

import os
import csv
import json
import numpy as np
from sklearn.datasets import make_blobs
from utils import accuracy
from tuning_scaling_utils import plot_decision_regions
from multiclass_utils import SoftmaxLogReg, plot_training_curves


print("="*70)
print("SOFTMAX LOGISTIC (multi-class)")
print("="*70)

out_dir = os.path.join("outputs", "softmax")
os.makedirs(out_dir, exist_ok=True)

X, t_multi = make_blobs(
    n_samples=[400, 400, 400, 400, 400],
    centers=[[0, 1], [4, 2], [8, 1], [2, 0], [6, 0]],
    n_features=2,
    random_state=2024,
    cluster_std=[1.0, 2.0, 1.0, 0.5, 0.5]
)

indices = np.arange(X.shape[0])
rng = np.random.RandomState(2024)
rng.shuffle(indices)

X_train, X_val, X_test = X[indices[:1000]], X[indices[1000:1500]], X[indices[1500:]]
t_train = t_multi[indices[:1000]]
t_val = t_multi[indices[1000:1500]]
t_test = t_multi[indices[1500:]]

# Tuning simple grid
learning_rates = [0.005, 0.01, 0.05, 0.1]
tols = [1e-5, 1e-4, 1e-3]

best = None
best_key = None
rows = []
for lr in learning_rates:
    for tol in tols:
        clf = SoftmaxLogReg(bias=-1, normalize=True)
        clf.fit(X_train, t_train, lr=lr, epochs=2000, X_val=X_val, t_val=t_val,
                tol=tol, n_epochs_no_update=10, record_history=False)
        v = accuracy(clf.predict(X_val), t_val)
        rows.append({'lr': lr, 'tol': tol, 'val_acc': float(v)})
        if best is None or v > best:
            best = v
            best_key = (lr, tol, clf)
        print(f"lr={lr:.4f}, tol={tol:.0e} -> val_acc={v:.4f}")

with open(os.path.join(out_dir, 'tuning_results.csv'), 'w', newline='') as cf:
    writer = csv.DictWriter(cf, fieldnames=['lr', 'tol', 'val_acc'])
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

best_clf = best_key[2]
train_acc = accuracy(best_clf.predict(X_train), t_train)
val_acc = accuracy(best_clf.predict(X_val), t_val)
test_acc = accuracy(best_clf.predict(X_test), t_test)

with open(os.path.join(out_dir, 'metrics.json'), 'w') as jf:
    json.dump({'train_acc': float(train_acc), 'val_acc': float(val_acc), 'test_acc': float(test_acc)}, jf, indent=2)

# Retrain best with history for curves
best_hist = SoftmaxLogReg(bias=-1, normalize=True)
best_hist.fit(X_train, t_train, lr=best_key[0], epochs=2000, X_val=X_val, t_val=t_val,
              tol=best_key[1], n_epochs_no_update=10, record_history=True)
fig = plot_training_curves(best_hist.history_, title_prefix="Softmax Logistic")
fig.savefig(os.path.join(out_dir, 'best_curves.png'), dpi=150)

plot_decision_regions(X_train, t_train, best_clf, title="Softmax Decision Regions", filename=os.path.join(out_dir, 'decision_regions.png'))

print("Saved outputs under outputs/softmax")


