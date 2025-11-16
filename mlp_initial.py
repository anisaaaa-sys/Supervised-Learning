"""
Part 2: Initial MLP Binary Classifier (basic version)

Run: python3 anisai/mlp_initial.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.datasets import make_blobs

from tuning_scaling_utils import plot_decision_regions
from utils import accuracy, add_bias
from mlp_utils import MLPBinaryLinRegClass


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
# Experiment with different hyperparameters
# -----------------------------------------------------------------------------
print("="*70)
print("INITIAL MLP - Binary task (basic version)")
print("="*70)

out_dir = os.path.join("outputs", "mlp_initial")
os.makedirs(out_dir, exist_ok=True)

# Experiment with different settings
learning_rates = [0.001, 0.01, 0.1]
epochs_list = [100, 500, 1000]
dim_hiddens = [4, 6, 8]

best = None
best_key = None

print("\nExperimenting with hyperparameters...")
for lr in learning_rates:
    for epochs in epochs_list:
        for dim_hidden in dim_hiddens:
            try:
                model = MLPBinaryLinRegClass(bias=-1, dim_hidden=dim_hidden)
                model.fit(X_train, t2_train, lr=lr, epochs=epochs)
                
                val_acc = accuracy(model.predict(X_val), t2_val)
                print(f"lr={lr:.3f}, epochs={epochs}, dim_hidden={dim_hidden} -> val_acc={val_acc:.4f}")
                
                if best is None or val_acc > best:
                    best = val_acc
                    best_key = (lr, epochs, dim_hidden, model)
            except Exception as e:
                print(f"Failed for lr={lr:.3f}, epochs={epochs}, dim_hidden={dim_hidden}: {e}")
                continue

print(f"\nBest result: lr={best_key[0]:.3f}, epochs={best_key[1]}, dim_hidden={best_key[2]}, val_acc={best:.4f}")

# Plot decision boundary for best model
plot_decision_regions(
    X_train, t2_train, best_key[3],
    title=f"Best MLP: LR={best_key[0]:.3f}, Epochs={best_key[1]}, Hidden={best_key[2]}",
    filename=os.path.join(out_dir, 'decision_regions.png')
)

# Final accuracies
train_acc = accuracy(best_key[3].predict(X_train), t2_train)
val_acc = accuracy(best_key[3].predict(X_val), t2_val)
test_acc = accuracy(best_key[3].predict(X_test), t2_test)

print(f"\nFinal accuracies:")
print(f"Train: {train_acc:.4f}")
print(f"Val: {val_acc:.4f}")
print(f"Test: {test_acc:.4f}")

print(f"\nSaved outputs under {out_dir}/")

