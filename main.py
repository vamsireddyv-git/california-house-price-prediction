"""Run the whole project end to end: python main.py

1. Load data and save it to data/california_housing.csv
2. Split 80/20 before any cleaning
3. Compare Linear Regression and Random Forest with 5-fold CV
4. Tune Random Forest with GridSearchCV
5. Test the tuned model once, save model, metrics and figures
6. Write reports/final_report.md
"""
from src import config
from src.data_loader import load_data, save_data
from src.evaluate import (
    evaluate,
    feature_importances,
    plot_actual_vs_predicted,
    plot_feature_importances,
    save_metrics,
)
from src.train import compare_models, save_model, split_data, tune_random_forest


def main():
    print("1. Loading data...")
    df = load_data()
    save_data(df, config.DATA_PATH)
    print(f"   Shape: {df.shape}, missing values: {int(df.isna().sum().sum())}")

    print("2. Splitting 80/20...")
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")

    print("3. Comparing models (5-fold CV)...")
    cv_results = compare_models(X_train, y_train)
    for name, scores in cv_results.items():
        print(f"   {name}: R2 {scores['r2']}, RMSE {scores['rmse']}")

    print("4. Tuning Random Forest with GridSearchCV...")
    best_model, best_params, best_cv_r2 = tune_random_forest(X_train, y_train)
    print(f"   Best params: {best_params}, Best CV R2: {best_cv_r2:.4f}")

    print("5. Testing once on the test set...")
    metrics, y_pred = evaluate(best_model, X_test, y_test)
    print(f"   Test R2 {metrics['r2']}, RMSE {metrics['rmse']}, MAE {metrics['mae']}")
    save_model(best_model)
    save_metrics({**metrics, "best_params": best_params, "cv_results": cv_results})
    importances = feature_importances(best_model)
    for name, value in importances:
        print(f"   {name}: {value:.3f}")
    plot_actual_vs_predicted(
        y_test, y_pred, config.FIGURES_DIR / "actual_vs_predicted.png"
    )
    plot_feature_importances(
        importances, config.FIGURES_DIR / "feature_importances.png"
    )

    print("6. Writing the final report...")
    report = f"""# California House Price Prediction — Final Report

## Result
Tuned Random Forest — test R2 {metrics['r2']}, RMSE {metrics['rmse']}
(about ${metrics['rmse'] * 100000:,.0f}), MAE {metrics['mae']}.

## Model comparison (5-fold CV)
- Linear Regression: R2 {cv_results['LinearRegression']['r2']}, RMSE {cv_results['LinearRegression']['rmse']}
- Random Forest: R2 {cv_results['RandomForest']['r2']}, RMSE {cv_results['RandomForest']['rmse']}

## Best parameters
{best_params} — Best CV R2 {best_cv_r2:.4f}

## What drives the price
Median income drives the price most, followed by how crowded a house
is and by location (latitude and longitude). House age and number of
rooms matter much less.

## What I would do next
A buyer should check income level and location first, because those
decide the price far more than the number of rooms.
"""
    config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.REPORT_PATH.write_text(report, encoding="utf-8")
    print("Done. Model, metrics, figures and report are saved.")
    print(f"Model: {config.MODEL_PATH}")
    print(f"Report: {config.REPORT_PATH}")


if __name__ == "__main__":
    main()
