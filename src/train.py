"""Split the data, compare models, tune the best one, save it."""
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split

from src import config
from src.preprocessing import build_model_pipeline


def split_data(df):
    """80/20 split, BEFORE any cleaning, so the test set stays unseen."""
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )


def compare_models(X_train, y_train):
    """5-fold CV for Linear Regression and Random Forest. Returns the scores."""
    cv = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    scoring = {"r2": "r2", "neg_rmse": "neg_root_mean_squared_error"}
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            random_state=config.RANDOM_STATE, n_jobs=-1
        ),
    }
    results = {}
    for name, model in models.items():
        pipe = build_model_pipeline(model)
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        results[name] = {
            "r2": round(float(scores["test_r2"].mean()), 4),
            "rmse": round(float(-scores["test_neg_rmse"].mean()), 4),
        }
    return results


def tune_random_forest(X_train, y_train):
    """GridSearchCV on Random Forest: n_estimators and max_depth."""
    pipe = build_model_pipeline(
        RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=-1)
    )
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 20],
    }
    grid = GridSearchCV(pipe, param_grid, cv=3, scoring="r2")
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, float(grid.best_score_)


def save_model(model, path=config.MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path=config.MODEL_PATH):
    return joblib.load(path)
