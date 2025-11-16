"""
Part 1: Hyperparameter Tuning for Linear Regression Classifier

Run: python3 tuning.py
"""

import os
import numpy as np
from sklearn.datasets import make_blobs
from tuning_scaling_utils import (NumpyLinRegClass, accuracy, grid_search, 
                          get_best_result, plot_line_results, 
                          plot_heatmap, plot_decision_regions)


print("="*70)
print("PART 1: HYPERPARAMETER TUNING")
print("="*70)

out_dir = os.path.join("outputs", "tuning")
os.makedirs(out_dir, exist_ok=True)

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------

X, t_multi = make_blobs(
    n_samples=[400, 400, 400, 400, 400], 
    centers=[[0,1], [4,2], [8,1], [2,0], [6,0]], 
    n_features=2, random_state=2024, 
    cluster_std=[1.0, 2.0, 1.0, 0.5, 0.5]
)

# Split data: 50% train, 25% validation, 25% test
indices = np.arange(X.shape[0])
rng = np.random.RandomState(2024)
rng.shuffle(indices)

X_train, X_val, X_test = X[indices[:1000]], X[indices[1000:1500]], X[indices[1500:]]
t_multi_train = t_multi[indices[:1000]]
t_multi_val = t_multi[indices[1000:1500]]
t_multi_test = t_multi[indices[1500:]]

# Binary classification: merge classes (0,1,2)->0 and (3,4)->1
t2_train = (t_multi_train >= 3).astype('int')
t2_val = (t_multi_val >= 3).astype('int')
t2_test = (t_multi_test >= 3).astype('int')

print(f"\nData: {X_train.shape[0]} train, {X_val.shape[0]} val, {X_test.shape[0]} test")
print(f"Classes: {np.sum(t2_train==0)} negative, {np.sum(t2_train==1)} positive")
print(f"Baseline accuracy (majority): {max(np.mean(t2_train==0), np.mean(t2_train==1)):.3f}")


# -----------------------------------------------------------------------------
# Grid search
# -----------------------------------------------------------------------------

print("\n" + "="*70)
print("GRID SEARCH (42 combinations)")
print("="*70 + "\n")

learning_rates = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
epochs_list = [50, 100, 300, 700]

results = grid_search(NumpyLinRegClass, X_train, t2_train, X_val, t2_val, 
                     learning_rates, epochs_list, verbose=True)


# -----------------------------------------------------------------------------
# Best result
# -----------------------------------------------------------------------------

best = get_best_result(results)

print("\n" + "="*70)
print("BEST RESULT")
print("="*70)
print(f"Learning Rate: {best['lr']}")
print(f"Epochs:        {best['epochs']}")
print(f"Train Acc:     {best['train_acc']:.4f}")
print(f"Val Acc:       {best['val_acc']:.4f}")
print(f"Improvement:   +{(best['val_acc'] - 0.6) * 100:.1f}% over baseline")
print("="*70)


# -----------------------------------------------------------------------------
# Visualizations
# -----------------------------------------------------------------------------

print("\nGenerating plots...")

plot_line_results(results, learning_rates, epochs_list, 
                 filename=os.path.join(out_dir, 'tuning_results_lines.png'))

plot_heatmap(results, learning_rates, epochs_list, 
            filename=os.path.join(out_dir, 'tuning_results_heatmap.png'))

plot_decision_regions(X_train, t2_train, best['model'],
                     title=f"Best Model: LR={best['lr']}, Epochs={best['epochs']}",
                     filename=os.path.join(out_dir, 'tuning_decision_boundary.png'))

print("\n" + "="*70)
print(f"DONE! Outputs saved under {out_dir}/")
print("="*70)
