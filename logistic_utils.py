"""
Utility functions and classifier for binary Logistic Regression
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import add_bias, accuracy


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def sigmoid(z):
    # Stable sigmoid
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


# (add_bias, accuracy) imported from utils


def bce_loss(probs, targets, eps=1e-12):
    # Binary cross-entropy
    probs = np.clip(probs, eps, 1.0 - eps)
    return -np.mean(targets * np.log(probs) + (1 - targets) * np.log(1 - probs))


# -----------------------------------------------------------------------------
# Model: Logistic Regression (binary)
# -----------------------------------------------------------------------------

class NumpyLogRegClass:
    """Binary Logistic Regression with SGD-like full-batch descent"""

    def __init__(self, bias=-1, normalize=True):
        self.bias = bias
        self.normalize = normalize
        self.trained_epochs_ = 0

    def _normalize_fit(self, X):
        if not self.normalize:
            self.feature_mean_ = None
            self.feature_std_ = None
            return X
        self.feature_mean_ = X.mean(axis=0)
        self.feature_std_ = X.std(axis=0)
        self.feature_std_[self.feature_std_ == 0] = 1.0
        return (X - self.feature_mean_) / self.feature_std_

    def _normalize_apply(self, X):
        if getattr(self, 'feature_mean_', None) is None:
            return X
        return (X - self.feature_mean_) / self.feature_std_

    def fit(self, X_train, t_train, lr=0.1, epochs=100,
            X_val=None, t_val=None, tol=0.0, n_epochs_no_update=5,
            record_history=True):
        # Prepare
        Xw = self._normalize_fit(X_train.astype(float, copy=True))
        t = t_train.astype(float, copy=False).reshape(-1, 1)
        if self.bias:
            Xw = add_bias(Xw, self.bias)
        N, M = Xw.shape
        self.weights = np.zeros((M, 1))

        # History
        self.history_ = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        } if record_history else None

        best_val = np.inf
        no_improve = 0
        self.trained_epochs_ = 0

        for e in range(epochs):
            # Forward
            logits = Xw @ self.weights
            probs = sigmoid(logits)
            # Gradient
            grad = (Xw.T @ (probs - t)) / N
            # Update
            self.weights -= lr * grad

            # Metrics
            if record_history:
                train_loss = bce_loss(probs, t)
                train_acc = accuracy((probs[:, 0] > 0.5), t_train)
                self.history_['train_loss'].append(train_loss)
                self.history_['train_acc'].append(train_acc)

                if X_val is not None and t_val is not None:
                    pv = self.predict_probability(X_val)
                    vl = bce_loss(pv.reshape(-1, 1), t_val.reshape(-1, 1))
                    va = accuracy((pv > 0.5), t_val)
                    self.history_['val_loss'].append(vl)
                    self.history_['val_acc'].append(va)

                    # Early stopping
                    if vl + tol < best_val:
                        best_val = vl
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= n_epochs_no_update:
                            self.trained_epochs_ = e + 1
                            return self

            self.trained_epochs_ = e + 1

        return self

    def predict_probability(self, X):
        Xw = self._normalize_apply(X.astype(float, copy=False))
        if self.bias:
            Xw = add_bias(Xw, self.bias)
        logits = Xw @ self.weights
        probs = sigmoid(logits)[:, 0]
        return probs

    def predict(self, X, threshold=0.5):
        probs = self.predict_probability(X)
        return probs > threshold


# -----------------------------------------------------------------------------
# Plotting: training curves
# -----------------------------------------------------------------------------

def plot_training_curves(history, title_prefix="Logistic Regression"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='train')
    if len(history['val_loss']) > 0:
        ax1.plot(history['val_loss'], label='val')
    ax1.set_title(f"{title_prefix} - Loss")
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('BCE Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['train_acc'], label='train')
    if len(history['val_acc']) > 0:
        ax2.plot(history['val_acc'], label='val')
    ax2.set_title(f"{title_prefix} - Accuracy")
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig