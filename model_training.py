
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from preprocessing import build_ml_pipeline

def train_model(df, target, model, test_size=0.2,
                task_type="classification"):

    # 1. Separate features and target
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    data = df.dropna(subset=[target]).copy()

    X = data.drop(columns=[target])
    y = data[target]

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    # 2. Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # 3. Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # 4. Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # 5. Combine preprocessing
    transformers = []

    if numerical_columns:
        transformers.append((
            "numeric",
            numerical_pipeline,
            numerical_columns
        ))

    if categorical_columns:
        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # 6. Build complete ML pipeline
    pipeline = build_ml_pipeline(
        X=X_train,
        model=model,
        task_type=task_type,
        k=5
    )

    # 7. Train-Test Split
    stratify_value = None

    if task_type == "classification":
        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if y.value_counts().min() >= 2:
            stratify_value = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_value
    )

    # 8. Train Model
    pipeline.fit(X_train, y_train)

    # 9. Predictions
    predictions = pipeline.predict(X_test)

    # 10. Return results
    return {
        "model": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "algorithm": type(model).__name__,
        "target": target
    }
