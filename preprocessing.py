
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, f_regression


def build_preprocessor(X):

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    transformers = []

    # Numerical preprocessing
    if numerical_columns:

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append((
            "num",
            numerical_pipeline,
            numerical_columns
        ))

    # Categorical preprocessing
    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append((
            "cat",
            categorical_pipeline,
            categorical_columns
        ))

    if not transformers:
        raise ValueError("No usable feature columns found.")

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return preprocessor


def build_ml_pipeline(X, model, task_type="classification", k=5):

    # Build preprocessing
    preprocessor = build_preprocessor(X)

    # Select feature scoring function
    score_function = (
        f_classif
        if task_type == "classification"
        else f_regression
    )

    # Complete ML pipeline
    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("feature_selection", SelectKBest(
            score_func=score_function,
            k=k
        )),
        ("model", model)
    ])

    return pipeline
