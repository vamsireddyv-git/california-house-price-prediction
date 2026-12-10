"""Load the dataset. It comes with scikit-learn, so no download link is needed."""
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_data():
    """Return the California Housing data as a DataFrame."""
    data = fetch_california_housing(as_frame=True)
    return data.frame


def save_data(df, path):
    """Save the DataFrame to CSV, so the data folder has the real file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
