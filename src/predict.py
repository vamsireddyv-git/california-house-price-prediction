"""Predict the price for one district.

Run it:  python -m src.predict
It loads models/best_model.pkl, so run main.py first.
"""
import pandas as pd

from src import config
from src.train import load_model


def predict_one(model, features):
    """features is a dict with the 8 feature names. Returns a price in $100,000."""
    row = pd.DataFrame([features], columns=config.FEATURES)
    return float(model.predict(row)[0])


if __name__ == "__main__":
    model = load_model()
    # One example district: middle income, 20-year-old house, 5 rooms.
    example = {
        "MedInc": 3.5, "HouseAge": 20.0, "AveRooms": 5.0, "AveBedrms": 1.0,
        "Population": 1200.0, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.5,
    }
    price = predict_one(model, example)
    print(f"Predicted median house value: ${price * 100000:,.0f}")
