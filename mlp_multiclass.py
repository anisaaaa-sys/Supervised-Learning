"""
Part 2: Multi-class MLP

Run: python3 anisai/mlp_multiclass.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import json
import csv
from sklearn.datasets import make_blobs

from tuning_scaling_utils import plot_decision_regions
from utils import accuracy, add_bias
from mlp_utils import logistic, logistic_diff


# -----------------------------------------------------------------------------
# Softmax function
# -----------------------------------------------------------------------------

def softmax(z):
    """Softmax activation function"""
    # Numerically stable softmax
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# -----------------------------------------------------------------------------
# Multi-class MLP
# -----------------------------------------------------------------------------

class MLPMultiClass:
    """Multi-class MLP with softmax output"""
    
    def __init__(self, bias=-1, dim_hidden=6, normalize=True, n_classes=5):
        self.bias = bias
        self.dim_hidden = dim_hidden
        self.normalize = normalize
        self.n_classes = n_classes
        
        self.activ = logistic
        self.activ_diff = logistic_diff
        
        self.feature_mean_ = None
        self.feature_std_ = None
    
    def _normalize_fit(self, X):
        """Fit normalization parameters"""
        if self.normalize:
            self.feature_mean_ = X.mean(axis=0)
            self.feature_std_ = X.std(axis=0)
            self.feature_std_[self.feature_std_ == 0] = 1.0
    
    def _normalize_apply(self, X):
        """Apply normalization"""
        if self.normalize and self.feature_mean_ is not None:
            return (X - self.feature_mean_) / self.feature_std_
        return X
    
    def forward(self, X):
        """Forward pass"""
        hidden_pre_activ = X @ self.weights1
        hidden_activ = self.activ(hidden_pre_activ)
        hidden_outs = add_bias(hidden_activ, self.bias)
        outputs = hidden_outs @ self.weights2
        return hidden_outs, outputs
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X_work = self._normalize_apply(X.astype(float, copy=False))
        Z = add_bias(X_work, self.bias)
        _, outputs = self.forward(Z)
        probs = softmax(outputs)
        return probs
    
    def predict(self, X):
        """Predict class labels"""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
    
    def fit(self, X_train, t_train, lr=0.001, epochs=100,
            X_val=None, t_val=None, tol=0.0, n_epochs_no_update=5,
            record_history=True):
        """Train the multi-class MLP"""
        self.lr = lr
        
        # Normalize features
        X_work = X_train.astype(float, copy=True)
        self._normalize_fit(X_work)
        X_work = self._normalize_apply(X_work)
        
        # Prepare targets (one-hot encoding)
        N = len(t_train)
        Y_train = np.zeros((N, self.n_classes))
        Y_train[np.arange(N), t_train] = 1
        
        dim_in = X_work.shape[1]
        dim_out = self.n_classes
        
        # Initialize weights
        self.weights1 = (np.random.rand(dim_in + 1, self.dim_hidden) * 2 - 1) / np.sqrt(dim_in)
        self.weights2 = (np.random.rand(self.dim_hidden + 1, dim_out) * 2 - 1) / np.sqrt(self.dim_hidden)
        
        X_train_bias = add_bias(X_work, self.bias)
        
        # History tracking
        if record_history:
            self.history_ = {
                'train_loss': [],
                'train_acc': [],
                'val_loss': [],
                'val_acc': []
            }
        
        # Early stopping
        best_val_loss = float('inf')
        no_improve = 0
        
        for e in range(epochs):
            # Forward pass
            hidden_outs, outputs = self.forward(X_train_bias)
            
            # Softmax probabilities
            P = softmax(outputs)
            
            # Categorical cross-entropy loss
            eps = 1e-12
            train_loss = -np.mean(np.sum(Y_train * np.log(P + eps), axis=1))
            
            # Training accuracy
            train_pred = np.argmax(P, axis=1)
            train_acc = accuracy(train_pred, t_train)
            
            # Backpropagation
            # Output delta: (P - Y) for softmax + cross-entropy
            out_deltas = (P - Y_train)
            
            # Backpropagate through hidden layer
            hiddenout_diffs = out_deltas @ self.weights2.T
            hiddenact_deltas = (hiddenout_diffs[:, 1:] * 
                               self.activ_diff(hidden_outs[:, 1:]))
            
            # Update weights
            self.weights2 -= self.lr * hidden_outs.T @ out_deltas
            self.weights1 -= self.lr * X_train_bias.T @ hiddenact_deltas
            
            # Record history
            if record_history:
                self.history_['train_loss'].append(train_loss)
                self.history_['train_acc'].append(train_acc)
                
                # Validation
                if X_val is not None and t_val is not None:
                    Pv = self.predict_proba(X_val)
                    val_loss = -np.mean(np.log(Pv[np.arange(len(t_val)), t_val] + eps))
                    val_pred = np.argmax(Pv, axis=1)
                    val_acc = accuracy(val_pred, t_val)
                    
                    self.history_['val_loss'].append(val_loss)
                    self.history_['val_acc'].append(val_acc)
                    
                    # Early stopping
                    if val_loss + tol < best_val_loss:
                        best_val_loss = val_loss
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= n_epochs_no_update:
                            self.trained_epochs_ = e + 1
                            return self
        
        self.trained_epochs_ = epochs
        return self


def plot_training_curves(history, title_prefix="MLP Multi-class"):
    """Plot training and validation curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    if history['val_loss']:
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (Categorical Cross-Entropy)', fontsize=12)
    ax1.set_title(f'{title_prefix} - Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    if history['val_acc']:
        ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title(f'{title_prefix} - Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

print("="*70)
print("MULTI-CLASS MLP")
print("="*70)

out_dir = os.path.join("outputs", "mlp_multiclass")
os.makedirs(out_dir, exist_ok=True)

# Load data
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

# Note: Sanity check on binary task could be done here if needed

# Tuning
learning_rates = [0.005, 0.01, 0.05, 0.1]
tols = [1e-5, 1e-4, 1e-3]
dim_hiddens = [6, 8, 10, 12]

best = None
best_key = None
rows = []

print("\nTUNING hyperparameters...")
for lr in learning_rates:
    for tol in tols:
        for dim_hidden in dim_hiddens:
            try:
                clf = MLPMultiClass(bias=-1, dim_hidden=dim_hidden, normalize=True, n_classes=5)
                clf.fit(
                    X_train, t_train,
                    lr=lr, epochs=2000,
                    X_val=X_val, t_val=t_val,
                    tol=tol, n_epochs_no_update=10,
                    record_history=False,
                )
                v = accuracy(clf.predict(X_val), t_val)
                rows.append({
                    'lr': lr,
                    'tol': tol,
                    'dim_hidden': dim_hidden,
                    'val_acc': float(v),
                    'trained_epochs': int(clf.trained_epochs_)
                })
                if best is None or v > best:
                    best = v
                    best_key = (lr, tol, dim_hidden, clf)
                print(f"lr={lr:.4f}, tol={tol:.0e}, dim_hidden={dim_hidden} -> val_acc={v:.4f}")
            except Exception as e:
                print(f"Failed for lr={lr:.4f}, tol={tol:.0e}, dim_hidden={dim_hidden}: {e}")
                continue

print("\nBest (val): lr=%.4f tol=%s dim_hidden=%d val_acc=%.4f" % 
      (best_key[0], f"{best_key[1]:.0e}", best_key[2], best))

# Save tuning results
with open(os.path.join(out_dir, 'tuning_results.csv'), 'w', newline='') as cf:
    writer = csv.DictWriter(cf, fieldnames=['lr', 'tol', 'dim_hidden', 'val_acc', 'trained_epochs'])
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

# Retrain best with history
best_model = MLPMultiClass(bias=-1, dim_hidden=best_key[2], normalize=True, n_classes=5)
best_model.fit(
    X_train, t_train,
    lr=best_key[0], epochs=2000,
    X_val=X_val, t_val=t_val,
    tol=best_key[1], n_epochs_no_update=10,
    record_history=True,
)

# Plot curves
fig = plot_training_curves(best_model.history_, title_prefix="Best MLP Multi-class")
fig.savefig(os.path.join(out_dir, 'best_curves.png'), dpi=150)
plt.close(fig)

# Decision regions
plot_decision_regions(X_train, t_train, best_model,
                      title="MLP Multi-class Decision Regions",
                      filename=os.path.join(out_dir, 'decision_regions.png'))

# Final metrics
train_acc = accuracy(best_model.predict(X_train), t_train)
val_acc = accuracy(best_model.predict(X_val), t_val)
test_acc = accuracy(best_model.predict(X_test), t_test)

print(f"\nFinal performance:")
print(f"Train acc: {train_acc:.4f}")
print(f"Val acc: {val_acc:.4f}")
print(f"Test acc: {test_acc:.4f}")

with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
    json.dump({
        'train_acc': float(train_acc),
        'val_acc': float(val_acc),
        'test_acc': float(test_acc),
        'best_lr': float(best_key[0]),
        'best_tol': float(best_key[1]),
        'best_dim_hidden': int(best_key[2])
    }, f, indent=2)

print(f"\nSaved outputs under {out_dir}/")

