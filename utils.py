"""Shared utility functions (avoid duplication across modules)."""

import numpy as np


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def add_bias(X, bias):
    """Add bias column to feature matrix."""
    N = X.shape[0]
    biases = np.ones((N, 1)) * bias
    return np.concatenate((biases, X), axis=1)


def accuracy(predicted, gold):
    """Mean of correct predictions."""
    return np.mean(predicted == gold)


