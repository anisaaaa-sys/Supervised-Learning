"""
Utility functions for hyperparameter tuning
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import add_bias, accuracy


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

# (add_bias, accuracy) imported from utils


# -----------------------------------------------------------------------------
# Model: Linear Regression Classifier
# -----------------------------------------------------------------------------

class NumpyLinRegClass:
    """Linear Regression Classifier for binary classification"""
    
    def __init__(self, bias=-1, normalize=True, max_grad_norm=None):
        """Initialize classifier
        
        Parameters:
        -----------
        bias : float
            Bias term (default: -1)
        normalize : bool
            If True, standardize features (mean 0, std 1) based on training data
        max_grad_norm : float | None
            If set, clip gradient to this L2 norm to avoid exploding updates
        """
        self.bias = bias
        self.normalize = normalize
        self.max_grad_norm = max_grad_norm
    
    def fit(self, X_train, t_train, lr=0.1, epochs=10):
        """Train the classifier using gradient descent"""
        X_work = X_train.astype(float, copy=True)
        
        # Standardize features if requested
        if self.normalize:
            self.feature_mean_ = X_work.mean(axis=0)
            self.feature_std_ = X_work.std(axis=0)
            # Avoid division by zero
            self.feature_std_[self.feature_std_ == 0] = 1.0
            X_work = (X_work - self.feature_mean_) / self.feature_std_
        else:
            self.feature_mean_ = None
            self.feature_std_ = None
        
        if self.bias:
            X_work = add_bias(X_work, self.bias)
        
        N, M = X_work.shape
        self.weights = weights = np.zeros(M)
        
        for epoch in range(epochs):
            with np.errstate(over='raise', invalid='raise'):
                # Compute gradient
                residual = X_work @ weights - t_train
                # Detect divergence early
                if np.any(~np.isfinite(residual)) or np.max(np.abs(residual)) > 1e8:
                    raise FloatingPointError("Residual exploded")
                grad = (X_work.T @ residual) / N
                # Optional gradient clipping
                if self.max_grad_norm is not None:
                    gnorm = np.linalg.norm(grad)
                    if gnorm > self.max_grad_norm and gnorm > 0:
                        grad = grad * (self.max_grad_norm / gnorm)
                # Update
                weights -= lr * grad
                # Numerical safety: stop if weights become non-finite
                if not np.all(np.isfinite(weights)):
                    raise FloatingPointError("Numerical overflow/underflow in weights update")
    
    def predict(self, X, threshold=0.5):
        """Predict class labels"""
        X_work = X.astype(float, copy=False)
        if getattr(self, 'feature_mean_', None) is not None:
            X_work = (X_work - self.feature_mean_) / self.feature_std_
        if self.bias:
            X_work = add_bias(X_work, self.bias)
        ys = X_work @ self.weights
        return ys > threshold


# -----------------------------------------------------------------------------
# Grid search
# -----------------------------------------------------------------------------

def grid_search(model_class, X_train, t_train, X_val, t_val, 
                learning_rates, epochs_list, verbose=True, **model_kwargs):
    """Perform grid search over hyperparameters
    
    Parameters:
    -----------
    model_class : class
        Classifier class to instantiate
    X_train : np.ndarray
        Training features
    t_train : np.ndarray
        Training labels
    X_val : np.ndarray
        Validation features
    t_val : np.ndarray
        Validation labels
    learning_rates : list
        List of learning rates to try
    epochs_list : list
        List of epoch counts to try
    verbose : bool
        Whether to print progress
        
    Returns:
    --------
    list : List of result dictionaries
    """
    results = []
    
    if verbose:
        print(f"{'Learning Rate':>15} | {'Epochs':>6} | {'Train Acc':>10} | {'Val Acc':>10}")
        print("-" * 60)
    
    for lr in learning_rates:
        for epochs in epochs_list:
            try:
                # Train model (with normalization and safe defaults)
                # Allow caller to override defaults via model_kwargs
                if 'normalize' not in model_kwargs:
                    model_kwargs['normalize'] = True
                if 'max_grad_norm' not in model_kwargs:
                    model_kwargs['max_grad_norm'] = 10.0
                model = model_class(**model_kwargs)
                model.fit(X_train, t_train, lr=lr, epochs=epochs)
                
                # Evaluate
                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val)
                
                train_acc = accuracy(train_pred, t_train)
                val_acc = accuracy(val_pred, t_val)
                
                results.append({
                    'lr': lr,
                    'epochs': epochs,
                    'train_acc': train_acc,
                    'val_acc': val_acc,
                    'model': model
                })
                
                if verbose:
                    print(f"{lr:15.4f} | {epochs:6d} | {train_acc:10.4f} | {val_acc:10.4f}")
            except FloatingPointError:
                if verbose:
                    print(f"{lr:15.4f} | {epochs:6d} | {'nan':>10} | {'nan':>10}   (skipped: numerical error)")
                continue
    
    return results


def get_best_result(results):
    """Find best result based on validation accuracy
    
    Parameters:
    -----------
    results : list
        List of result dictionaries from grid_search
        
    Returns:
    --------
    dict : Best result dictionary
    """
    best_idx = max(range(len(results)), key=lambda i: results[i]['val_acc'])
    return results[best_idx]


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def plot_line_results(results, learning_rates, epochs_list, filename=None):
    """Plot validation accuracy vs hyperparameters
    
    Parameters:
    -----------
    results : list
        List of result dictionaries
    learning_rates : list
        List of learning rates tested
    epochs_list : list
        List of epochs tested
    filename : str, optional
        Filename to save plot
    """
    # Organize results
    results_by_epochs = {epochs: [] for epochs in epochs_list}
    results_by_lr = {lr: [] for lr in learning_rates}
    
    for r in results:
        results_by_epochs[r['epochs']].append((r['lr'], r['val_acc']))
        results_by_lr[r['lr']].append((r['epochs'], r['val_acc']))
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Accuracy vs learning rate
    for epochs in epochs_list:
        data = sorted(results_by_epochs[epochs])
        lrs = [d[0] for d in data]
        accs = [d[1] for d in data]
        ax1.plot(lrs, accs, marker='o', label=f'{epochs} epochs')
    
    ax1.set_xlabel('Learning Rate', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Validation Accuracy vs Learning Rate', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.6, color='r', linestyle='--', alpha=0.5, label='Baseline')
    
    # Plot 2: Accuracy vs epochs
    for lr in learning_rates:
        data = sorted(results_by_lr[lr])
        eps = [d[0] for d in data]
        accs = [d[1] for d in data]
        ax2.plot(eps, accs, marker='o', label=f'LR={lr}')
    
    ax2.set_xlabel('Number of Epochs', fontsize=12)
    ax2.set_ylabel('Validation Accuracy', fontsize=12)
    ax2.set_title('Validation Accuracy vs Epochs', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.6, color='r', linestyle='--', alpha=0.5, label='Baseline')
    
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=150)
        print(f"✓ Saved: {filename}")
    plt.show()


def plot_heatmap(results, learning_rates, epochs_list, filename=None):
    """Plot heatmap of validation accuracies
    
    Parameters:
    -----------
    results : list
        List of result dictionaries
    learning_rates : list
        List of learning rates tested
    epochs_list : list
        List of epochs tested
    filename : str, optional
        Filename to save plot
    """
    # Create matrix
    heatmap_data = np.zeros((len(epochs_list), len(learning_rates)))
    for i, epochs in enumerate(epochs_list):
        for j, lr in enumerate(learning_rates):
            for r in results:
                if r['epochs'] == epochs and r['lr'] == lr:
                    heatmap_data[i, j] = r['val_acc']
                    break
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    plt.colorbar(im, label='Validation Accuracy')
    
    ax.set_xlabel('Learning Rate', fontsize=12)
    ax.set_ylabel('Number of Epochs', fontsize=12)
    ax.set_title('Validation Accuracy Heatmap', fontsize=14, fontweight='bold')
    
    ax.set_xticks(range(len(learning_rates)))
    ax.set_xticklabels([f'{lr:.3f}' for lr in learning_rates], rotation=45)
    ax.set_yticks(range(len(epochs_list)))
    ax.set_yticklabels(epochs_list)
    
    # Add text annotations
    for i in range(len(epochs_list)):
        for j in range(len(learning_rates)):
            ax.text(j, i, f'{heatmap_data[i, j]:.3f}',
                   ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=150)
        print(f"✓ Saved: {filename}")
    plt.show()


def plot_decision_regions(X, t, clf, title="Decision Regions", filename=None):
    """Plot decision boundaries
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (N x 2)
    t : np.ndarray
        Labels (N,)
    clf : classifier
        Trained classifier with predict method
    title : str
        Plot title
    filename : str, optional
        Filename to save plot
    """
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.2, cmap='Paired')
    plt.scatter(X[:, 0], X[:, 1], c=t, s=10.0, cmap='Paired')
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(title)
    plt.xlabel("x0")
    plt.ylabel("x1")
    
    if filename:
        plt.savefig(filename, dpi=150)
        print(f"✓ Saved: {filename}")
    plt.show()

