"""Test the trained model once, and save the metrics and figures."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def evaluate(model, X_test, y_test):
    """Return R2, RMSE and MAE on the test set, plus the predictions."""
    y_pred = model.predict(X_test)
    return {
        "r2": round(float(r2_score(y_test, y_pred)), 4),
        "rmse": round(float(mean_squared_error(y_test, y_pred) ** 0.5), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
    }, y_pred


def feature_importances(model):
    """Feature name -> importance, sorted highest first."""
    importances = model.named_steps["model"].feature_importances_
    return sorted(
        zip(config.FEATURES, importances), key=lambda x: -x[1]
    )


def save_metrics(metrics, path=config.METRICS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def plot_actual_vs_predicted(y_test, y_pred, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.scatter(y_test, y_pred, s=5)
    plt.xlabel("Actual price ($100,000)")
    plt.ylabel("Predicted price ($100,000)")
    plt.title("Actual vs Predicted House Price")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_feature_importances(importances, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [n for n, _ in importances]
    values = [v for _, v in importances]
    plt.figure()
    plt.barh(names[::-1], values[::-1])
    plt.xlabel("Importance")
    plt.title("Feature Importances")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path
