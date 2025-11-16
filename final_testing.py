"""
Part 3: Final Testing on Held-out Test Set

Run: python3 anisai/final_testing.py
"""

import numpy as np
import os
import json
from sklearn.datasets import make_blobs
from sklearn.metrics import precision_score, recall_score, f1_score

from utils import accuracy
from tuning_scaling_utils import NumpyLinRegClass
from logistic_utils import NumpyLogRegClass
from mlp_utils import MLPBinaryClass
from multiclass_utils import OneVsRestLogReg, SoftmaxLogReg
from mlp_multiclass import MLPMultiClass


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def calculate_precision_recall(y_true, y_pred, positive_class=1):
    """Calculate precision, recall, and F1 for specified class"""
    precision = precision_score(y_true, y_pred, labels=[positive_class], average='binary', zero_division=0)
    recall = recall_score(y_true, y_pred, labels=[positive_class], average='binary', zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=[positive_class], average='binary', zero_division=0)
    return precision, recall, f1


def print_table(title, headers, rows):
    """Print a formatted table"""
    print(f"\n{title}")
    print("=" * 80)
    # Determine column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))
    
    # Print header
    header_str = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_str)
    print("-" * len(header_str))
    
    # Print rows
    for row in rows:
        row_str = " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row))
        print(row_str)


# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
print("="*80)
print("PART 3: FINAL TESTING ON HELD-OUT TEST SET")
print("="*80)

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

out_dir = os.path.join("outputs", "final_testing")
os.makedirs(out_dir, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. Binary Classification Task
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("1. BINARY CLASSIFICATION TASK (X, t2)")
print("="*80)

# Load best hyperparameters (you may need to adjust these based on your tuning results)
# For linear regression - use best from tuning
linreg_best_lr = 0.1  # Adjust based on your results
linreg_best_epochs = 700  # Adjust based on your results

# For logistic regression - use best from tuning
logreg_best_lr = 0.001  # Adjust based on your results
logreg_best_tol = 1e-4  # Adjust based on your results

# For MLP - use best from tuning
mlp_best_lr = 0.01  # Adjust based on your results
mlp_best_tol = 1e-4  # Adjust based on your results
mlp_best_dim_hidden = 8  # Adjust based on your results

print("\nTraining classifiers with best hyperparameters...")

# Train Linear Regression
print("Training Linear Regression...")
linreg = NumpyLinRegClass(bias=-1, normalize=True)
linreg.fit(X_train, t2_train, lr=linreg_best_lr, epochs=linreg_best_epochs)

# Train Logistic Regression
print("Training Logistic Regression...")
logreg = NumpyLogRegClass(bias=-1, normalize=True)
logreg.fit(
    X_train, t2_train,
    lr=logreg_best_lr, epochs=2000,
    X_val=X_val, t_val=t2_val,
    tol=logreg_best_tol, n_epochs_no_update=10,
    record_history=False
)

# Train MLP
print("Training MLP...")
mlp = MLPBinaryClass(bias=-1, dim_hidden=mlp_best_dim_hidden, normalize=True)
mlp.fit(
    X_train, t2_train,
    lr=mlp_best_lr, epochs=2000,
    X_val=X_val, t_val=t2_val,
    tol=mlp_best_tol, n_epochs_no_update=10,
    record_history=False
)

# Evaluate all classifiers
results_binary = {
    'linear_regression': {},
    'logistic_regression': {},
    'mlp': {}
}

for name, model in [('linear_regression', linreg), ('logistic_regression', logreg), ('mlp', mlp)]:
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    
    train_acc = accuracy(train_pred, t2_train)
    val_acc = accuracy(val_pred, t2_val)
    test_acc = accuracy(test_pred, t2_test)
    
    # Precision, Recall, F1 for class 1 (test set)
    test_precision, test_recall, test_f1 = calculate_precision_recall(t2_test, test_pred, positive_class=1)
    
    results_binary[name] = {
        'train_acc': float(train_acc),
        'val_acc': float(val_acc),
        'test_acc': float(test_acc),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'test_f1': float(test_f1)
    }

# Print accuracy table
print_table(
    "Binary Classification - Accuracy Results",
    ['Classifier', 'Train Acc', 'Val Acc', 'Test Acc'],
    [
        ['Linear Regression', f"{results_binary['linear_regression']['train_acc']:.4f}",
         f"{results_binary['linear_regression']['val_acc']:.4f}",
         f"{results_binary['linear_regression']['test_acc']:.4f}"],
        ['Logistic Regression', f"{results_binary['logistic_regression']['train_acc']:.4f}",
         f"{results_binary['logistic_regression']['val_acc']:.4f}",
         f"{results_binary['logistic_regression']['test_acc']:.4f}"],
        ['MLP', f"{results_binary['mlp']['train_acc']:.4f}",
         f"{results_binary['mlp']['val_acc']:.4f}",
         f"{results_binary['mlp']['test_acc']:.4f}"]
    ]
)

# Print precision/recall table
print_table(
    "Binary Classification - Precision & Recall for Class 1 (Test Set)",
    ['Classifier', 'Precision', 'Recall', 'F1-Score'],
    [
        ['Linear Regression',
         f"{results_binary['linear_regression']['test_precision']:.4f}",
         f"{results_binary['linear_regression']['test_recall']:.4f}",
         f"{results_binary['linear_regression']['test_f1']:.4f}"],
        ['Logistic Regression',
         f"{results_binary['logistic_regression']['test_precision']:.4f}",
         f"{results_binary['logistic_regression']['test_recall']:.4f}",
         f"{results_binary['logistic_regression']['test_f1']:.4f}"],
        ['MLP',
         f"{results_binary['mlp']['test_precision']:.4f}",
         f"{results_binary['mlp']['test_recall']:.4f}",
         f"{results_binary['mlp']['test_f1']:.4f}"]
    ]
)

# Save binary results
with open(os.path.join(out_dir, 'binary_results.json'), 'w') as f:
    json.dump(results_binary, f, indent=2)


# -----------------------------------------------------------------------------
# 2. Multi-class Classification Task
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("2. MULTI-CLASS CLASSIFICATION TASK (X, t_multi)")
print("="*80)

# Load best hyperparameters (adjust based on your results)
ovr_best_lr = 0.1  # Adjust based on your results
ovr_best_tol = 1e-4  # Adjust based on your results

softmax_best_lr = 0.1  # Adjust based on your results
softmax_best_tol = 1e-4  # Adjust based on your results

mlp_multi_best_lr = 0.05  # Adjust based on your results
mlp_multi_best_tol = 1e-4  # Adjust based on your results
mlp_multi_best_dim_hidden = 10  # Adjust based on your results

print("\nTraining classifiers with best hyperparameters...")

# Train One-vs-Rest
print("Training One-vs-Rest...")
ovr = OneVsRestLogReg(bias=-1, normalize=True)
ovr.fit(
    X_train, t_multi_train,
    lr=ovr_best_lr, epochs=2000,
    X_val=X_val, t_val=t_multi_val,
    tol=ovr_best_tol, n_epochs_no_update=10
)

# Train Softmax
print("Training Softmax...")
softmax = SoftmaxLogReg(bias=-1, normalize=True)
softmax.fit(
    X_train, t_multi_train,
    lr=softmax_best_lr, epochs=2000,
    X_val=X_val, t_val=t_multi_val,
    tol=softmax_best_tol, n_epochs_no_update=10,
    record_history=False
)

# Train MLP Multi-class
print("Training MLP Multi-class...")
mlp_multi = MLPMultiClass(bias=-1, dim_hidden=mlp_multi_best_dim_hidden, normalize=True, n_classes=5)
mlp_multi.fit(
    X_train, t_multi_train,
    lr=mlp_multi_best_lr, epochs=2000,
    X_val=X_val, t_val=t_multi_val,
    tol=mlp_multi_best_tol, n_epochs_no_update=10,
    record_history=False
)

# Evaluate all classifiers
results_multiclass = {
    'one_vs_rest': {},
    'softmax': {},
    'mlp_multiclass': {}
}

for name, model in [('one_vs_rest', ovr), ('softmax', softmax), ('mlp_multiclass', mlp_multi)]:
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    
    train_acc = accuracy(train_pred, t_multi_train)
    val_acc = accuracy(val_pred, t_multi_val)
    test_acc = accuracy(test_pred, t_multi_test)
    
    results_multiclass[name] = {
        'train_acc': float(train_acc),
        'val_acc': float(val_acc),
        'test_acc': float(test_acc)
    }

# Print accuracy table
print_table(
    "Multi-class Classification - Accuracy Results",
    ['Classifier', 'Train Acc', 'Val Acc', 'Test Acc'],
    [
        ['One-vs-Rest', f"{results_multiclass['one_vs_rest']['train_acc']:.4f}",
         f"{results_multiclass['one_vs_rest']['val_acc']:.4f}",
         f"{results_multiclass['one_vs_rest']['test_acc']:.4f}"],
        ['Softmax', f"{results_multiclass['softmax']['train_acc']:.4f}",
         f"{results_multiclass['softmax']['val_acc']:.4f}",
         f"{results_multiclass['softmax']['test_acc']:.4f}"],
        ['MLP Multi-class', f"{results_multiclass['mlp_multiclass']['train_acc']:.4f}",
         f"{results_multiclass['mlp_multiclass']['val_acc']:.4f}",
         f"{results_multiclass['mlp_multiclass']['test_acc']:.4f}"]
    ]
)

# Save multi-class results
with open(os.path.join(out_dir, 'multiclass_results.json'), 'w') as f:
    json.dump(results_multiclass, f, indent=2)


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("SUMMARY")
print("="*80)

print("\nAll results saved to:")
print(f"  - {out_dir}/binary_results.json")
print(f"  - {out_dir}/multiclass_results.json")

print("\nKey observations:")
print("1. Binary task: Compare linear regression, logistic regression, and MLP")
print("2. Multi-class task: Compare one-vs-rest, softmax, and MLP")
print("3. Check if test performance is slightly lower than validation (as expected)")
print("4. Analyze precision/recall for binary task class 1")

print("\n" + "="*80)

