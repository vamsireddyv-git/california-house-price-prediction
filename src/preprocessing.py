"""Preprocessing: one small pipeline used by every model.

All 8 features are numbers, so there is no one-hot encoding here.
Median imputation fills any missing value, StandardScaler puts
every feature on the same scale, which Linear Regression needs.
"""
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def build_model_pipeline(model):
    """Preprocessing + model in one Pipeline, so nothing leaks."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])
