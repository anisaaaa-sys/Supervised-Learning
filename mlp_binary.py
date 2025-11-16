"""
Part 2: Binary MLP (Improved version with all enhancements)

Run: python3 anisai/mlp_binary.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import json
import csv
from sklearn.datasets import make_blobs

from tuning_scaling_utils import plot_decision_regions
from utils import accuracy
from mlp_utils import MLPBinaryClass, plot_training_curves


# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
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
t_multi_train = t_multi[indices[:1000]]
t_multi_val = t_multi[indices[1000:1500]]
t_multi_test = t_multi[indices[1500:]]

# Binary labels
t2_train = (t_multi_train >= 3).astype('int')
t2_val = (t_multi_val >= 3).astype('int')
t2_test = (t_multi_test >= 3).astype('int')


# -----------------------------------------------------------------------------
# a) b) c) d) Train improved MLP with tracking and early stopping
# -----------------------------------------------------------------------------
print("="*70)
print("IMPROVED MLP - Binary task")
print("="*70)

out_dir = os.path.join("outputs", "mlp_binary")
os.makedirs(out_dir, exist_ok=True)

# Example single run (you'll tune below)
model = MLPBinaryClass(bias=-1, dim_hidden=6, normalize=True)
model.fit(
    X_train,
    t2_train,
    lr=0.01,
    epochs=1000,
    X_val=X_val,
    t_val=t2_val,
    tol=1e-4,
    n_epochs_no_update=10,
    record_history=True,
)

print(f"Trained epochs: {model.trained_epochs_}")

# Curves
fig = plot_training_curves(model.history_, title_prefix="Binary MLP")
curves_path = os.path.join(out_dir, 'c_d_e_curves.png')
fig.savefig(curves_path, dpi=150)
plt.close(fig)
print(f"Saved: {curves_path}")

# Decision regions
dec_path = os.path.join(out_dir, 'decision_regions.png')
plot_decision_regions(X_train, t2_train, model, 
                      title="MLP Decision Regions", filename=dec_path)

# Accuracies
train_acc = accuracy(model.predict(X_train), t2_train)
val_acc = accuracy(model.predict(X_val), t2_val)
test_acc = accuracy(model.predict(X_test), t2_test)
print(f"Accuracy: train={train_acc:.4f}, val={val_acc:.4f}, test={test_acc:.4f}")

# Save metrics for a–e
with open(os.path.join(out_dir, 'a_b_c_d_e_metrics.json'), 'w') as f:
    json.dump({
        'trained_epochs': int(model.trained_epochs_),
        'train_acc': float(train_acc),
        'val_acc': float(val_acc),
        'test_acc': float(test_acc)
    }, f, indent=2)


# -----------------------------------------------------------------------------
# e) Hyperparameter tuning (lr, tol, dim_hidden)
# -----------------------------------------------------------------------------
learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]
tols = [1e-5, 1e-4, 1e-3]
dim_hiddens = [4, 6, 8, 10, 12]

print("\nTUNING hyperparameters (lr, tol, dim_hidden)...")
best = None
best_key = None
rows = []

for lr in learning_rates:
    for tol in tols:
        for dim_hidden in dim_hiddens:
            try:
                m = MLPBinaryClass(bias=-1, dim_hidden=dim_hidden, normalize=True)
                m.fit(
                    X_train, t2_train,
                    lr=lr, epochs=2000,
                    X_val=X_val, t_val=t2_val,
                    tol=tol, n_epochs_no_update=10,
                    record_history=False,
                )
                v = accuracy(m.predict(X_val), t2_val)
                rows.append({
                    'lr': lr, 
                    'tol': tol, 
                    'dim_hidden': dim_hidden,
                    'val_acc': float(v), 
                    'trained_epochs': int(m.trained_epochs_)
                })
                if best is None or v > best:
                    best = v
                    best_key = (lr, tol, dim_hidden, m)
                print(f"lr={lr:.4f}, tol={tol:.0e}, dim_hidden={dim_hidden} -> val_acc={v:.4f} (epochs={m.trained_epochs_})")
            except Exception as e:
                print(f"Failed for lr={lr:.4f}, tol={tol:.0e}, dim_hidden={dim_hidden}: {e}")
                continue

print("\nBest (val): lr=%.4f tol=%s dim_hidden=%d val_acc=%.4f" % 
      (best_key[0], f"{best_key[1]:.0e}", best_key[2], best))

# Save tuning table for report (CSV)
with open(os.path.join(out_dir, 'e_tuning_results.csv'), 'w', newline='') as cf:
    writer = csv.DictWriter(cf, fieldnames=['lr', 'tol', 'dim_hidden', 'val_acc', 'trained_epochs'])
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

# Plot curves for best (retrain with history ON)
best_model = MLPBinaryClass(bias=-1, dim_hidden=best_key[2], normalize=True)
best_model.fit(
    X_train, t2_train,
    lr=best_key[0], epochs=2000,
    X_val=X_val, t_val=t2_val,
    tol=best_key[1], n_epochs_no_update=10,
    record_history=True,
)
fig2 = plot_training_curves(best_model.history_, title_prefix="Best MLP Binary")
best_curves_path = os.path.join(out_dir, 'f_best_curves.png')
fig2.savefig(best_curves_path, dpi=150)
plt.close(fig2)
print(f"Saved: {best_curves_path}")


# -----------------------------------------------------------------------------
# g) Non-determinism: run 10 times and report mean/std accuracy
# -----------------------------------------------------------------------------
print("\nRunning 10 trials with best hyperparameters...")
accs = []
for i in range(10):
    m = MLPBinaryClass(bias=-1, dim_hidden=best_key[2], normalize=True)
    m.fit(
        X_train, t2_train,
        lr=best_key[0], epochs=2000,
        X_val=X_val, t_val=t2_val,
        tol=best_key[1], n_epochs_no_update=10,
        record_history=False,
    )
    accs.append(accuracy(m.predict(X_val), t2_val))
    print(f"Trial {i+1}/10: val_acc={accs[-1]:.4f}")

print("Mean val acc: %.4f, Std: %.4f" % (np.mean(accs), np.std(accs)))

# Save g) summary
with open(os.path.join(out_dir, 'g_repeat_summary.json'), 'w') as jf:
    json.dump({
        'val_accs': [float(a) for a in accs], 
        'mean': float(np.mean(accs)), 
        'std': float(np.std(accs))
    }, jf, indent=2)

print("\nSaved per-subtask artifacts under outputs/mlp_binary:")
print("- decision_regions.png, a_b_c_d_e_metrics.json")
print("- c_d_e_curves.png")
print("- e_tuning_results.csv, f_best_curves.png")
print("- g_repeat_summary.json")

