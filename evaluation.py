
import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(model, X_test, y_test,
                   task_type="classification"):

    # Predictions
    y_pred = model.predict(X_test)

    # Actual vs Predicted
    results_df = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": y_pred
    })

    # Classification
    if task_type == "classification":

        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )
        }

        cm = confusion_matrix(y_test, y_pred)

        return metrics, results_df, cm

    # Regression
    elif task_type == "regression":

        mse = mean_squared_error(y_test, y_pred)

        metrics = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2 Score": r2_score(y_test, y_pred)
        }

        return metrics, results_df, None

    else:
        raise ValueError(
            "task_type must be classification or regression"
        )


# Save trained model
def save_model(model, filename="best_model.pkl"):

    joblib.dump(model, filename)

    return filename


# Generate reports
def generate_report(metrics, results_df):

    metrics_df = pd.DataFrame(
        list(metrics.items()),
        columns=["Metric", "Value"]
    )

    return metrics_df, results_df
