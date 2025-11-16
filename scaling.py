"""
Part 1: Scaling experiment for Linear Regression Classifier

Run: python3 anisai/scaling.py
"""

import os
import numpy as np
from sklearn.datasets import make_blobs
from tuning_scaling_utils import (
    NumpyLinRegClass,
    grid_search,
    get_best_result,
    plot_line_results,
    plot_heatmap,
    plot_decision_regions,
)


# -----------------------------------------------------------------------------
# Standard scaler
# -----------------------------------------------------------------------------
class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) * (1.0 / self.std_)

    def inverse_transform(self, X_scaled):
        return X_scaled * self.std_ + self.mean_


print("="*70)
print("PART 1: SCALING EXPERIMENT")
print("="*70)

out_dir = os.path.join("outputs", "scaling")
os.makedirs(out_dir, exist_ok=True)

# -----------------------------------------------------------------------------
# Load and split data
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

print(f"Data: {X_train.shape[0]} train, {X_val.shape[0]} val, {X_test.shape[0]} test")


# -----------------------------------------------------------------------------
# Define hyperparameters
# -----------------------------------------------------------------------------
learning_rates = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
epochs_list = [50, 100, 300, 700]


# -----------------------------------------------------------------------------
# Unscaled data experiment
# -----------------------------------------------------------------------------
print("\n" + "-"*70)
print("UNSCALED DATA")
print("-"*70)
results_unscaled = grid_search(
    NumpyLinRegClass,
    X_train,
    t2_train,
    X_val,
    t2_val,
    learning_rates,
    epochs_list,
    verbose=True,
    normalize=False,            # external scaling off
    max_grad_norm=10.0,
)
best_unscaled = get_best_result(results_unscaled)
print(f"Best (unscaled) -> LR={best_unscaled['lr']}, epochs={best_unscaled['epochs']}, val_acc={best_unscaled['val_acc']:.4f}")


# -----------------------------------------------------------------------------
# Scaled data experiment
# -----------------------------------------------------------------------------
print("\n" + "-"*70)
print("STANDARD SCALER (train-fitted)")
print("-"*70)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

results_scaled = grid_search(
    NumpyLinRegClass,
    X_train_s,
    t2_train,
    X_val_s,
    t2_val,
    learning_rates,
    epochs_list,
    verbose=True,
    normalize=False,            # model does NOT normalize; we did it externally
    max_grad_norm=10.0,
)
best_scaled = get_best_result(results_scaled)
print(f"Best (scaled) -> LR={best_scaled['lr']}, epochs={best_scaled['epochs']}, val_acc={best_scaled['val_acc']:.4f}")


# -----------------------------------------------------------------------------
# Visualizations
# -----------------------------------------------------------------------------
print("\nGenerating plots...")
plot_line_results(results_unscaled, learning_rates, epochs_list, filename=os.path.join(out_dir, 'scaling_unscaled_lines.png'))
plot_heatmap(results_unscaled, learning_rates, epochs_list, filename=os.path.join(out_dir, 'scaling_unscaled_heatmap.png'))
plot_line_results(results_scaled, learning_rates, epochs_list, filename=os.path.join(out_dir, 'scaling_scaled_lines.png'))
plot_heatmap(results_scaled, learning_rates, epochs_list, filename=os.path.join(out_dir, 'scaling_scaled_heatmap.png'))

# Decision boundaries for best scaled
plot_decision_regions(X_train_s, t2_train, best_scaled['model'],
                      title=f"Scaled Best: LR={best_scaled['lr']}, Epochs={best_scaled['epochs']}",
                      filename=os.path.join(out_dir, 'scaling_best_scaled_decision_boundary.png'))


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("SCALING SUMMARY")
print("="*70)
print(f"Unscaled best:  LR={best_unscaled['lr']}, epochs={best_unscaled['epochs']}, val_acc={best_unscaled['val_acc']:.4f}")
print(f"Scaled best:    LR={best_scaled['lr']}, epochs={best_scaled['epochs']}, val_acc={best_scaled['val_acc']:.4f}")
print(f"PNG files saved under {out_dir}/")