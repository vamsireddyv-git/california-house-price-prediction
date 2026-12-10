# California House Price Prediction — Final Report

## Result
Tuned Random Forest — test R2 0.806, RMSE 0.5042
(about $50,420), MAE 0.3268.

## Model comparison (5-fold CV)
- Linear Regression: R2 0.6115, RMSE 0.7205
- Random Forest: R2 0.8047, RMSE 0.5109

## Best parameters
{'model__max_depth': None, 'model__n_estimators': 200} — Best CV R2 0.8012

## What drives the price
Median income drives the price most, followed by how crowded a house
is and by location (latitude and longitude). House age and number of
rooms matter much less.

## What I would do next
A buyer should check income level and location first, because those
decide the price far more than the number of rooms.
