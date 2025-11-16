"""
MLP (Multi-Layer Perceptron) utilities for Part 2
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import add_bias, accuracy


# -----------------------------------------------------------------------------
# Activation functions
# -----------------------------------------------------------------------------

def logistic(x):
    """Logistic (sigmoid) activation function"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to avoid overflow


def logistic_diff(y):
    """Derivative of logistic function given output y"""
    return y * (1 - y)


def sigmoid(x):
    """Sigmoid activation (alias for logistic)"""
    return logistic(x)


# -----------------------------------------------------------------------------
# Model: Binary MLP with Linear Regression Output
# -----------------------------------------------------------------------------

class MLPBinaryLinRegClass:
    """A multi-layer neural network with one hidden layer for binary classification
    
    Uses linear regression style output (MSE loss) initially, then improved
    with probability prediction and cross-entropy loss.
    """
    
    def __init__(self, bias=-1, dim_hidden=6):
        """Initialize the hyperparameters"""
        self.bias = bias
        self.dim_hidden = dim_hidden
        
        self.activ = logistic
        self.activ_diff = logistic_diff
        
    def forward(self, X):
        """Perform one forward step.
        
        Parameters:
        -----------
        X : np.ndarray
            Input features with bias already added (N x M+1)
            
        Returns:
        --------
        hidden_outs : np.ndarray
            Outputs of hidden layer with bias (N x dim_hidden+1)
        outputs : np.ndarray
            Outputs of final layer (N x 1)
        """
        # Forward pass through first layer (input -> hidden)
        # X is (N, M+1) where first column is bias
        # weights1 is (M+1, dim_hidden)
        hidden_pre_activ = X @ self.weights1  # (N, dim_hidden)
        
        # Apply activation function
        hidden_activ = self.activ(hidden_pre_activ)  # (N, dim_hidden)
        
        # Add bias column to hidden layer outputs
        hidden_outs = add_bias(hidden_activ, self.bias)  # (N, dim_hidden+1)
        
        # Forward pass through second layer (hidden -> output)
        # hidden_outs is (N, dim_hidden+1)
        # weights2 is (dim_hidden+1, 1)
        outputs = hidden_outs @ self.weights2  # (N, 1)
        
        return hidden_outs, outputs
    
    def fit(self, X_train, t_train, lr=0.001, epochs=100):
        """Initialize the weights. Train *epochs* many epochs.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features (N x M)
        t_train : np.ndarray
            Training labels (N,)
        lr : float
            Learning rate
        epochs : int
            Number of training epochs
        """
        self.lr = lr
        
        # Turn t_train into a column vector
        T_train = t_train.reshape(-1, 1)
        
        dim_in = X_train.shape[1]
        dim_out = T_train.shape[1]
        
        # Initialize the weights
        # Xavier-like initialization
        self.weights1 = (np.random.rand(dim_in + 1, self.dim_hidden) * 2 - 1) / np.sqrt(dim_in)
        self.weights2 = (np.random.rand(self.dim_hidden + 1, dim_out) * 2 - 1) / np.sqrt(self.dim_hidden)
        
        X_train_bias = add_bias(X_train, self.bias)
        
        for e in range(epochs):
            # Forward pass
            hidden_outs, outputs = self.forward(X_train_bias)
            
            # Compute deltas (MSE loss gradient)
            out_deltas = (outputs - T_train)
            
            # Backpropagate through hidden layer
            hiddenout_diffs = out_deltas @ self.weights2.T  # (N, dim_hidden+1)
            
            # Apply derivative of activation function (skip bias column)
            hiddenact_deltas = (hiddenout_diffs[:, 1:] * 
                               self.activ_diff(hidden_outs[:, 1:]))
            
            # Update weights
            self.weights2 -= self.lr * hidden_outs.T @ out_deltas
            self.weights1 -= self.lr * X_train_bias.T @ hiddenact_deltas
    
    def predict(self, X, threshold=0.5):
        """Predict the class for the members of X"""
        Z = add_bias(X, self.bias)
        forw = self.forward(Z)[1]
        score = forw[:, 0]
        return (score > threshold).astype(int)


# -----------------------------------------------------------------------------
# Model: Improved Binary MLP with Probability Prediction
# -----------------------------------------------------------------------------

class MLPBinaryClass:
    """Improved MLP for binary classification with probability prediction,
    loss tracking, validation support, and early stopping.
    """
    
    def __init__(self, bias=-1, dim_hidden=6, normalize=True):
        """Initialize the hyperparameters"""
        self.bias = bias
        self.dim_hidden = dim_hidden
        self.normalize = normalize
        
        self.activ = logistic
        self.activ_diff = logistic_diff
        
        # For feature scaling
        self.feature_mean_ = None
        self.feature_std_ = None
        
    def _normalize_fit(self, X):
        """Fit normalization parameters on training data"""
        if self.normalize:
            self.feature_mean_ = X.mean(axis=0)
            self.feature_std_ = X.std(axis=0)
            self.feature_std_[self.feature_std_ == 0] = 1.0
    
    def _normalize_apply(self, X):
        """Apply normalization to features"""
        if self.normalize and self.feature_mean_ is not None:
            return (X - self.feature_mean_) / self.feature_std_
        return X
    
    def forward(self, X):
        """Perform forward pass"""
        hidden_pre_activ = X @ self.weights1
        hidden_activ = self.activ(hidden_pre_activ)
        hidden_outs = add_bias(hidden_activ, self.bias)
        outputs = hidden_outs @ self.weights2
        return hidden_outs, outputs
    
    def predict_probability(self, X):
        """Predict probability of belonging to positive class"""
        X_work = self._normalize_apply(X.astype(float, copy=False))
        Z = add_bias(X_work, self.bias)
        _, outputs = self.forward(Z)
        # Apply sigmoid to get probabilities
        probs = self.activ(outputs[:, 0])
        return probs
    
    def predict(self, X, threshold=0.5):
        """Predict class labels"""
        probs = self.predict_probability(X)
        return (probs > threshold).astype(int)
    
    def fit(self, X_train, t_train, lr=0.001, epochs=100,
            X_val=None, t_val=None, tol=0.0, n_epochs_no_update=5,
            record_history=True):
        """Train the MLP with optional validation and early stopping"""
        self.lr = lr
        
        # Normalize features
        X_work = X_train.astype(float, copy=True)
        self._normalize_fit(X_work)
        X_work = self._normalize_apply(X_work)
        
        # Prepare targets
        T_train = t_train.reshape(-1, 1)
        dim_in = X_work.shape[1]
        dim_out = T_train.shape[1]
        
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
            
            # Compute probabilities
            probs = self.activ(outputs[:, 0])
            
            # Binary cross-entropy loss
            eps = 1e-12
            train_loss = -np.mean(t_train * np.log(probs + eps) + 
                                  (1 - t_train) * np.log(1 - probs + eps))
            
            # Training accuracy
            train_pred = (probs > 0.5).astype(int)
            train_acc = accuracy(train_pred, t_train)
            
            # Backpropagation
            # Output delta: derivative of cross-entropy with sigmoid
            out_deltas = (probs - t_train).reshape(-1, 1)
            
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
                    val_probs = self.predict_probability(X_val)
                    val_loss = -np.mean(t_val * np.log(val_probs + eps) + 
                                       (1 - t_val) * np.log(1 - val_probs + eps))
                    val_pred = (val_probs > 0.5).astype(int)
                    val_acc = accuracy(val_pred, t_val)
                    
                    self.history_['val_loss'].append(val_loss)
                    self.history_['val_acc'].append(val_acc)
                    
                    # Early stopping check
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


# -----------------------------------------------------------------------------
# Plotting: training curves
# -----------------------------------------------------------------------------

def plot_training_curves(history, title_prefix="MLP Binary Classification"):
    """Plot training and validation loss/accuracy curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    if history['val_loss']:
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (Binary Cross-Entropy)', fontsize=12)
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

