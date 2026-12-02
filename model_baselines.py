import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class PreviousMonthRegressor(RegressorMixin, BaseEstimator):
    """Predict the current value using the previous month's observed value."""

    def __init__(self, feature="leadership_closing_headcount_lag1"):
        self.feature = feature

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.asarray(X[self.feature], dtype=float)
