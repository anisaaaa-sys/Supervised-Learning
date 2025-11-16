"""Multi-class classifiers: One-vs-Rest logistic and Softmax logistic."""

import numpy as np
import matplotlib.pyplot as plt
from utils import add_bias, accuracy
from logistic_utils import NumpyLogRegClass


# -----------------------------------------------------------------------------
# One-vs-Rest using binary logistic per class
# -----------------------------------------------------------------------------

class OneVsRestLogReg:
    def __init__(self, bias=-1, normalize=True):
        self.bias = bias
        self.normalize = normalize
        self.classifiers = []

    def fit(self, X_train, t_train, lr=0.1, epochs=1000, X_val=None, t_val=None,
            tol=1e-4, n_epochs_no_update=10):
        self.num_classes_ = int(np.max(t_train)) + 1
        self.classifiers = []
        for k in range(self.num_classes_):
            yk = (t_train == k).astype(int)
            clf = NumpyLogRegClass(bias=self.bias, normalize=self.normalize)
            clf.fit(X_train, yk, lr=lr, epochs=epochs,
                    X_val=(X_val if t_val is not None else None),
                    t_val=((t_val == k).astype(int) if t_val is not None else None),
                    tol=tol, n_epochs_no_update=n_epochs_no_update,
                    record_history=False)
            self.classifiers.append(clf)
        return self

    def predict_proba(self, X):
        # K probabilities per sample
        ps = [clf.predict_probability(X) for clf in self.classifiers]
        return np.vstack(ps).T  # shape (N, K)

    def predict(self, X):
        P = self.predict_proba(X)
        return np.argmax(P, axis=1)


# -----------------------------------------------------------------------------
# Softmax logistic regression (multinomial)
# -----------------------------------------------------------------------------

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / np.sum(expz, axis=1, keepdims=True)


def one_hot(t, K):
    Y = np.zeros((t.shape[0], K))
    Y[np.arange(t.shape[0]), t] = 1
    return Y


class SoftmaxLogReg:
    def __init__(self, bias=-1, normalize=True):
        self.bias = bias
        self.normalize = normalize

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

    def fit(self, X_train, t_train, lr=0.1, epochs=1000,
            X_val=None, t_val=None, tol=0.0, n_epochs_no_update=10,
            record_history=True):
        Xw = self._normalize_fit(X_train.astype(float, copy=True))
        if self.bias:
            Xw = add_bias(Xw, self.bias)
        N, M = Xw.shape
        K = int(np.max(t_train)) + 1
        Y = one_hot(t_train, K)  # (N, K)
        self.weights = np.zeros((M, K))
        self.trained_epochs_ = 0

        self.history_ = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []} if record_history else None
        best_val = np.inf
        no_improve = 0

        for e in range(epochs):
            scores = Xw @ self.weights  # (N, K)
            P = softmax(scores)         # (N, K)
            # Cross-entropy
            train_loss = -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1))
            preds = np.argmax(P, axis=1)
            train_acc = accuracy(preds, t_train)
            # Gradient
            grad = (Xw.T @ (P - Y)) / N  # (M, K)
            self.weights -= lr * grad

            if record_history:
                self.history_['train_loss'].append(train_loss)
                self.history_['train_acc'].append(train_acc)
                if X_val is not None and t_val is not None:
                    Pv = self.predict_proba(X_val)
                    val_loss = -np.mean(np.log(Pv[np.arange(Pv.shape[0]), t_val] + 1e-12))
                    val_preds = np.argmax(Pv, axis=1)
                    val_acc = accuracy(val_preds, t_val)
                    self.history_['val_loss'].append(val_loss)
                    self.history_['val_acc'].append(val_acc)
                    if val_loss + tol < best_val:
                        best_val = val_loss
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= n_epochs_no_update:
                            self.trained_epochs_ = e + 1
                            return self
            self.trained_epochs_ = e + 1

        return self

    def predict_proba(self, X):
        Xw = self._normalize_apply(X.astype(float, copy=False))
        if self.bias:
            Xw = add_bias(Xw, self.bias)
        P = softmax(Xw @ self.weights)
        return P

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def plot_training_curves(history, title_prefix="Softmax Logistic Regression"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history['train_loss'], label='train')
    if len(history['val_loss']) > 0:
        ax1.plot(history['val_loss'], label='val')
    ax1.set_title(f"{title_prefix} - Loss")
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(history['train_acc'], label='train')
    if len(history['val_acc']) > 0:
        ax2.plot(history['val_acc'], label='val')
    ax2.set_title(f"{title_prefix} - Accuracy")
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


