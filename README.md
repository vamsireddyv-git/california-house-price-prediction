# California House Price Prediction

Week 7, Day 1 — end-to-end regression project, built from scratch.

**Problem:** predict the median house value in a California district,
so a buyer or a bank can check if a listed price is fair.

**Dataset:** California Housing (scikit-learn), 20,640 districts.
Features: MedInc, HouseAge, AveRooms, AveBedrms, Population,
AveOccup, Latitude, Longitude. Target: MedHouseVal ($100,000 units).

**Result:** tuned Random Forest — test R2 0.806, RMSE 0.504
(about $50,400), MAE 0.327. Linear Regression baseline: CV R2 0.611.

## How to run in VS Code

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

That runs everything: load data, split, train, tune, evaluate,
and saves the model, metrics and figures.

## Project structure

```
├── main.py                 # runs the whole pipeline
├── requirements.txt
├── README.md
├── data/
│   └── california_housing.csv
├── notebooks/
│   └── 01_house_price_project.ipynb
├── src/
│   ├── config.py           # settings: paths, test size, random state
│   ├── data_loader.py      # load / save the dataset
│   ├── preprocessing.py    # imputer + scaler pipeline
│   ├── train.py            # split, compare models, tune, save model
│   ├── evaluate.py         # test metrics + figures
│   └── predict.py          # predict the price for one district
├── models/
│   └── best_model.pkl
└── reports/
    ├── metrics.json
    ├── final_report.md
    └── figures/
        ├── actual_vs_predicted.png
        └── feature_importances.png
```

## Files

- `main.py` — start here, it calls the `src/` modules in order.
- `notebooks/01_house_price_project.ipynb` — the same work, step by step,
  with outputs, for the assignment submission.
- `src/predict.py` — `python -m src.predict` predicts one example district.
