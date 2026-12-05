import hashlib
import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ML AutoPilot — Automated ML Workbench",
    page_icon=":material/smart_toy:",
    layout="wide",
)


# ==================================================
# SESSION STATE
# ==================================================

DEFAULT_SESSION_VALUES = {
    "df": None,
    "clean_df": None,
    "dataset_name": None,
    "upload_signature": None,
    "last_uploader_signature": None,
    "best_model": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "task_type": None,
    "target": None,
    "algorithm": None,
    "best_params": None,
    "best_cv_score": None,
    "cv_folds_used": None,
    "training_info": None,
}

for key, value in DEFAULT_SESSION_VALUES.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# HELPER FUNCTIONS
# ==================================================


def reset_model_state():
    """Clear trained model and evaluation artifacts from session state."""
    keys = [
        "best_model",
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "task_type",
        "target",
        "algorithm",
        "best_params",
        "best_cv_score",
        "cv_folds_used",
        "training_info",
    ]
    for key in keys:
        st.session_state[key] = None


def prepare_dataset(data):
    """Drop empty columns, duplicate rows, and exported index columns."""
    result = data.copy()
    result = result.dropna(axis=1, how="all")
    result = result.drop_duplicates()

    unnamed_cols = [
        col
        for col in result.columns
        if str(col).strip().lower().startswith("unnamed:")
    ]
    return result.drop(columns=unnamed_cols, errors="ignore")


def load_dataset_bytes(file_bytes, name):
    """Load CSV bytes into session state when content changes."""
    new_df = pd.read_csv(io.BytesIO(file_bytes))
    st.session_state["df"] = new_df
    st.session_state["clean_df"] = None
    st.session_state["dataset_name"] = name
    st.session_state["upload_signature"] = hashlib.sha256(file_bytes).hexdigest()
    reset_model_state()


def build_pipeline(X, algorithm):
    """Build a preprocessing + estimator scikit-learn pipeline."""
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm),
    ])


def evaluate_trained_model(model, X_test, y_test, task_type):
    """Compute evaluation metrics, prediction table, and optional confusion matrix."""
    predictions = model.predict(X_test)
    results_df = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": predictions,
    })

    metrics = {}
    cm = None

    if task_type == "classification":
        metrics["Accuracy"] = accuracy_score(y_test, predictions)
        metrics["Precision"] = precision_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        metrics["Recall"] = recall_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        metrics["F1 score"] = f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_test, predictions)
    else:
        metrics["MAE"] = mean_absolute_error(y_test, predictions)
        metrics["RMSE"] = float(np.sqrt(mean_squared_error(y_test, predictions)))
        if len(y_test) > 1:
            metrics["R2 score"] = r2_score(y_test, predictions)

    return metrics, results_df, cm


def get_parameter_grid(algorithm_name):
    """Return GridSearchCV search space for the selected algorithm."""
    if algorithm_name in ["Random Forest Classifier", "Random Forest Regressor"]:
        return {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10],
            "model__min_samples_split": [2, 5],
        }
    if algorithm_name in ["Decision Tree Classifier", "Decision Tree Regressor"]:
        return {
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5],
        }
    if algorithm_name == "Logistic Regression":
        return {"model__C": [0.1, 1, 10]}
    if algorithm_name == "Linear Regression":
        return {"model__fit_intercept": [True, False]}
    return {}


# ==================================================
# SIDEBAR WORKFLOW TRACKER
# ==================================================

df_state = st.session_state["df"]
has_data = df_state is not None
has_cleaned = st.session_state["clean_df"] is not None
has_model = st.session_state["best_model"] is not None
has_tuned = st.session_state["best_cv_score"] is not None

with st.sidebar:
    st.markdown("## :material/smart_toy: ML AutoPilot")
    st.caption("Automate · Explore · Predict")
    st.divider()
    st.markdown("**Workflow progress**")

    pipeline_steps = [
        ("1. Upload dataset", has_data),
        ("2. Data overview & EDA", has_data),
        ("3. Data cleaning", has_cleaned or has_data),
        ("4. Preprocessing & split", has_model),
        ("5. Model training", has_model),
        ("6. Hyperparameter tuning", has_tuned),
        ("7. Results & export", has_model),
    ]

    for label, completed in pipeline_steps:
        icon = ":green[:material/check_circle:]" if completed else ":gray[:material/radio_button_unchecked:]"
        st.markdown(f"{icon} {label}")

    st.divider()
    st.info(
        "Use cross-validation in Step 6 to validate hyperparameters before exporting your model.",
        title="Workflow tip",
        icon=":material/lightbulb:",
    )


# ==================================================
# HEADER & LIVE PIPELINE OVERVIEW
# ==================================================

with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title(":material/monitoring: Machine learning automation")
        st.caption(
            "Explore tabular datasets, configure preprocessing, train models, tune hyperparameters, and export artifacts."
        )
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        if has_tuned:
            st.badge("Model optimized", icon=":material/auto_awesome:", color="green")
        elif has_model:
            st.badge("Model trained", icon=":material/check_circle:", color="blue")
        elif has_data:
            st.badge("Dataset loaded", icon=":material/table_chart:", color="primary")
        else:
            st.badge("Awaiting dataset", icon=":material/upload_file:", color="gray")

df_preview_work = (
    st.session_state["clean_df"]
    if st.session_state["clean_df"] is not None
    else (prepare_dataset(df_state) if has_data else None)
)

with st.container(border=True):
    st.markdown("**Pipeline overview**")
    stage1, stage2, stage3, stage4 = st.columns(4)

    dataset_value = (
        f"{df_state.shape[0]:,} × {df_state.shape[1]}"
        if has_data
        else "Not loaded"
    )
    dataset_help = (
        f"Source: {st.session_state['dataset_name']}"
        if st.session_state["dataset_name"]
        else "Upload a CSV file or load the sample dataset below."
    )
    stage1.metric(
        "Dataset",
        dataset_value,
        icon=":material/database:",
        border=True,
        height="stretch",
        help=dataset_help,
    )

    clean_value = (
        f"{df_preview_work.shape[0]:,} rows"
        if df_preview_work is not None
        else "Pending"
    )
    stage2.metric(
        "Working data",
        clean_value,
        icon=":material/cleaning_services:",
        border=True,
        height="stretch",
        help="Rows available after removing duplicates and empty/unnamed columns.",
    )

    model_value = (
        st.session_state["algorithm"]
        if has_model
        else "Not trained"
    )
    stage3.metric(
        "Active model",
        model_value,
        icon=":material/model_training:",
        border=True,
        height="stretch",
        help=f"Target: {st.session_state['target']}" if st.session_state["target"] else "Select a target and train a model.",
    )

    opt_value = (
        f"CV {st.session_state['best_cv_score']:.4f}"
        if has_tuned
        else ("Baseline ready" if has_model else "Pending")
    )
    stage4.metric(
        "Validation",
        opt_value,
        icon=":material/tune:",
        border=True,
        height="stretch",
        help="Best cross-validation score from GridSearchCV.",
    )


# ==================================================
# 1. DATASET UPLOAD
# ==================================================

sample_csv_path = Path(__file__).parent / "data.csv"

with st.container(border=True):
    st.subheader(":material/upload_file: Dataset upload")
    upload_col, status_col = st.columns([1.3, 1], vertical_alignment="top")

    with upload_col:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Upload a tabular CSV dataset with feature columns and a target column.",
        )

        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.getvalue()
                current_signature = hashlib.sha256(file_bytes).hexdigest()

                if st.session_state["last_uploader_signature"] != current_signature:
                    st.session_state["last_uploader_signature"] = current_signature
                    load_dataset_bytes(file_bytes, uploaded_file.name)
                    st.rerun()
            except Exception as error:
                st.error(f"CSV reading error: {error}")

        if sample_csv_path.exists():
            if st.button(
                "Load sample dataset (data.csv)",
                icon=":material/dataset:",
                width="content",
                key="load_sample_dataset",
            ):
                try:
                    sample_bytes = sample_csv_path.read_bytes()
                    load_dataset_bytes(sample_bytes, "data.csv")
                    st.rerun()
                except Exception as error:
                    st.error(f"Failed to load sample dataset: {error}")

    df = st.session_state["df"]

    with status_col:
        if df is not None:
            st.success(
                f"Active dataset: **{st.session_state['dataset_name'] or 'Uploaded CSV'}**",
                icon=":material/check_circle:",
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Rows", f"{df.shape[0]:,}", border=True)
            m2.metric("Columns", f"{df.shape[1]:,}", border=True)
            m3.metric("Missing", f"{int(df.isnull().sum().sum()):,}", border=True)
        else:
            st.info(
                "Upload a CSV file on the left, or load the bundled `data.csv` sample to explore the full pipeline.",
                title="Ready to start",
                icon=":material/info:",
            )


if df is not None:

    # ==================================================
    # 2. DATA OVERVIEW
    # ==================================================

    with st.container(border=True):
        st.subheader(":material/table_view: Data overview")

        tab1, tab2, tab3 = st.tabs(["Preview", "Statistics", "Missing values"])

        with tab1:
            st.dataframe(
                df.head(10),
                width="stretch",
                alt="First 10 rows of the uploaded dataset",
            )

        with tab2:
            st.dataframe(
                df.describe(include="all").T,
                width="stretch",
                alt="Summary statistics for all dataset columns",
            )

        with tab3:
            missing_df = pd.DataFrame({
                "Column": df.columns,
                "Missing values": df.isnull().sum().values,
                "Missing percentage": (df.isnull().mean().values * 100).round(2),
            })
            st.dataframe(
                missing_df,
                width="stretch",
                alt="Missing value count and percentage per column",
            )

    # ==================================================
    # 3. EXPLORATORY DATA ANALYSIS
    # ==================================================

    with st.container(border=True):
        st.subheader(":material/query_stats: Exploratory data analysis")

        numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
        categorical_columns = df.select_dtypes(exclude=np.number).columns.tolist()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total rows", f"{df.shape[0]:,}", border=True)
        col2.metric("Numeric features", len(numeric_columns), border=True)
        col3.metric("Categorical features", len(categorical_columns), border=True)

        chart1, chart2 = st.columns(2)

        with chart1:
            if numeric_columns:
                selected_num = st.selectbox(
                    "Numerical column",
                    numeric_columns,
                    key="eda_numeric_col",
                )
                fig = px.histogram(
                    df,
                    x=selected_num,
                    title=f"{selected_num} distribution",
                )
                st.plotly_chart(
                    fig,
                    width="stretch",
                    alt=f"Histogram showing the distribution of {selected_num}",
                )
            else:
                st.caption("No numerical columns detected.")

        with chart2:
            if categorical_columns:
                selected_cat = st.selectbox(
                    "Categorical column",
                    categorical_columns,
                    key="eda_categorical_col",
                )
                counts = (
                    df[selected_cat]
                    .fillna("Missing")
                    .astype(str)
                    .value_counts()
                    .reset_index()
                )
                counts.columns = [selected_cat, "Count"]
                fig = px.pie(
                    counts,
                    names=selected_cat,
                    values="Count",
                    title=f"{selected_cat} breakdown",
                )
                st.plotly_chart(
                    fig,
                    width="stretch",
                    alt=f"Pie chart showing category proportions for {selected_cat}",
                )
            else:
                st.caption("No categorical columns detected.")

        if len(numeric_columns) >= 2:
            st.markdown("**Feature correlation heatmap**")
            corr = df[numeric_columns].corr()
            fig = px.imshow(
                corr,
                text_auto=".2f",
                title="Numeric feature correlation",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Correlation heatmap across numeric features",
            )

    # ==================================================
    # 4. DATA CLEANING
    # ==================================================

    with st.container(border=True):
        st.subheader(":material/cleaning_services: Data cleaning")

        clean_col1, clean_col2, clean_col3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        clean_col1.metric("Duplicate rows", int(df.duplicated().sum()), border=True)
        clean_col2.metric("Missing cells", int(df.isnull().sum().sum()), border=True)

        with clean_col3:
            if st.button(
                "Clean dataset",
                icon=":material/cleaning_services:",
                width="stretch",
                key="clean_dataset_btn",
            ):
                st.session_state["clean_df"] = prepare_dataset(df)
                reset_model_state()
                st.rerun()

        df_work = (
            st.session_state["clean_df"]
            if st.session_state["clean_df"] is not None
            else prepare_dataset(df)
        )

        st.caption(
            f"Working dataset: {df_work.shape[0]:,} rows × {df_work.shape[1]} columns"
        )

        removed_cols = [col for col in df.columns if col not in df_work.columns]
        if removed_cols:
            st.info(
                "Excluded empty/unnamed columns: " + ", ".join(map(str, removed_cols)),
                icon=":material/filter_alt:",
            )

    # ==================================================
    # 5 & 6. PREPROCESSING, MODEL SELECTION & TRAINING
    # ==================================================

    if len(df_work.columns) < 2:
        st.warning("Dataset must contain at least two usable columns.")
    else:
        preferred_targets = ["diagnosis", "target", "class", "label"]
        target_index = len(df_work.columns) - 1
        for preferred in preferred_targets:
            matches = [
                i
                for i, col in enumerate(df_work.columns)
                if str(col).strip().lower() == preferred
            ]
            if matches:
                target_index = matches[0]
                break

        cfg_col, model_col = st.columns(2)

        with cfg_col:
            with st.container(border=True):
                st.subheader(":material/tune: Preprocessing & split")

                target = st.selectbox(
                    "Target column",
                    df_work.columns.tolist(),
                    index=target_index,
                    key="target_column_select",
                )

                task_type = st.segmented_control(
                    "ML task",
                    ["classification", "regression"],
                    default="classification",
                    required=True,
                    format_func=lambda v: "Classification" if v == "classification" else "Regression",
                    key="selected_task_type",
                    width="stretch",
                )

                test_size = st.slider(
                    "Test split percentage",
                    min_value=10,
                    max_value=40,
                    value=20,
                    key="test_split_slider",
                )

                st.caption(
                    "Numeric: median imputation + standard scaling · Categorical: most-frequent imputation + one-hot encoding"
                )

                target_missing = int(df_work[target].isnull().sum())
                if target_missing == len(df_work):
                    st.error(
                        "Selected target column is completely empty. Choose a valid target column."
                    )
                elif target_missing > 0:
                    st.warning(
                        f"{target_missing} rows have missing target values and will be excluded from training."
                    )
                else:
                    st.success(
                        f"Target `{target}` has no missing values.",
                        icon=":material/check_circle:",
                    )

        with model_col:
            with st.container(border=True):
                st.subheader(":material/model_training: Model selection & training")

                if task_type == "classification":
                    algorithms = {
                        "Random Forest Classifier": RandomForestClassifier(
                            n_estimators=100, random_state=42
                        ),
                        "Decision Tree Classifier": DecisionTreeClassifier(
                            random_state=42
                        ),
                        "Logistic Regression": LogisticRegression(max_iter=2000),
                    }
                else:
                    algorithms = {
                        "Random Forest Regressor": RandomForestRegressor(
                            n_estimators=100, random_state=42
                        ),
                        "Decision Tree Regressor": DecisionTreeRegressor(
                            random_state=42
                        ),
                        "Linear Regression": LinearRegression(),
                    }

                algorithm_name = st.selectbox(
                    "Algorithm",
                    list(algorithms.keys()),
                    key="algorithm_select",
                )

                train_clicked = st.button(
                    "Train model",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                    key="train_model_btn",
                )

                if train_clicked:
                    reset_model_state()
                    try:
                        valid_rows = df_work[target].notna()
                        training_df = df_work.loc[valid_rows].copy()

                        X = training_df.drop(columns=[target])
                        y = training_df[target]

                        X = X.dropna(axis=1, how="all")

                        id_columns = [
                            col
                            for col in X.columns
                            if str(col).strip().lower() in ["id", "index", "unnamed: 0"]
                        ]
                        X = X.drop(columns=id_columns, errors="ignore")

                        if target_missing > 0:
                            st.warning(
                                f"Excluded {target_missing} rows with missing target values."
                            )

                        if len(X) < 5:
                            raise ValueError("Not enough valid rows for training.")
                        if X.shape[1] == 0:
                            raise ValueError("No usable feature columns available.")

                        if task_type == "classification":
                            if y.nunique() < 2:
                                raise ValueError(
                                    "Classification requires at least two target classes."
                                )
                            class_counts = y.value_counts()
                            stratify_value = None
                            test_count = int(np.ceil(len(y) * test_size / 100))
                            train_count = len(y) - test_count
                            if (
                                class_counts.min() >= 2
                                and test_count >= y.nunique()
                                and train_count >= y.nunique()
                            ):
                                stratify_value = y
                        else:
                            stratify_value = None

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=test_size / 100,
                            random_state=42,
                            stratify=stratify_value,
                        )

                        pipeline = build_pipeline(X_train, algorithms[algorithm_name])

                        with st.spinner("Training model..."):
                            pipeline.fit(X_train, y_train)

                        st.session_state["best_model"] = pipeline
                        st.session_state["X_train"] = X_train
                        st.session_state["X_test"] = X_test
                        st.session_state["y_train"] = y_train
                        st.session_state["y_test"] = y_test
                        st.session_state["task_type"] = task_type
                        st.session_state["target"] = target
                        st.session_state["algorithm"] = algorithm_name
                        st.session_state["best_params"] = None
                        st.session_state["best_cv_score"] = None
                        st.session_state["cv_folds_used"] = None
                        st.session_state["training_info"] = {
                            "train_rows": len(X_train),
                            "test_rows": len(X_test),
                            "features": X.shape[1],
                        }
                        st.rerun()

                    except Exception as error:
                        st.error(f"Training error: {error}")

                if st.session_state["training_info"] is not None:
                    info = st.session_state["training_info"]
                    st.success(
                        f"Trained **{st.session_state['algorithm']}** on {info['train_rows']:,} rows ({info['features']} features).",
                        icon=":material/check_circle:",
                    )

        # ==================================================
        # 7. MODEL OPTIMIZATION
        # ==================================================

        with st.container(border=True):
            st.subheader(":material/rocket_launch: Hyperparameter optimization")

            opt_left, opt_right = st.columns([1.4, 1], vertical_alignment="bottom")

            with opt_left:
                cv_folds = st.slider(
                    "Cross-validation folds",
                    min_value=2,
                    max_value=5,
                    value=3,
                    key="optimization_cv_folds",
                )

            trained_model = st.session_state["best_model"]

            with opt_right:
                run_opt = st.button(
                    "Run GridSearchCV optimization",
                    type="primary",
                    icon=":material/auto_awesome:",
                    width="stretch",
                    disabled=trained_model is None,
                    key="run_optimization_btn",
                )

            if trained_model is None:
                st.caption("Train a baseline model above to unlock GridSearchCV optimization.")
            elif run_opt:
                try:
                    model = st.session_state["best_model"]
                    saved_algorithm = st.session_state["algorithm"]
                    saved_task = st.session_state["task_type"]
                    X_train = st.session_state["X_train"]
                    y_train = st.session_state["y_train"]

                    param_grid = get_parameter_grid(saved_algorithm)
                    if not param_grid:
                        raise ValueError("No optimization parameters available.")

                    if saved_task == "classification":
                        min_class_count = int(y_train.value_counts().min())
                        actual_cv = min(cv_folds, min_class_count)
                    else:
                        actual_cv = min(cv_folds, len(y_train))

                    if actual_cv < 2:
                        raise ValueError("Not enough samples for cross-validation.")

                    scoring = "accuracy" if saved_task == "classification" else "r2"

                    with st.spinner("Running GridSearchCV optimization..."):
                        search = GridSearchCV(
                            estimator=model,
                            param_grid=param_grid,
                            cv=actual_cv,
                            scoring=scoring,
                            n_jobs=-1,
                            error_score="raise",
                        )
                        search.fit(X_train, y_train)

                    st.session_state["best_model"] = search.best_estimator_
                    st.session_state["best_params"] = search.best_params_
                    st.session_state["best_cv_score"] = search.best_score_
                    st.session_state["cv_folds_used"] = actual_cv
                    st.rerun()

                except Exception as error:
                    st.error(f"Optimization error: {error}")

            if st.session_state["best_cv_score"] is not None:
                st.success(
                    f"Optimization complete — best {st.session_state['cv_folds_used']}-fold CV score: **{st.session_state['best_cv_score']:.4f}**",
                    icon=":material/verified:",
                )

        # ==================================================
        # 8. RESULTS & DOWNLOAD
        # ==================================================

        with st.container(border=True):
            st.subheader(":material/leaderboard: Results & export")

            model = st.session_state["best_model"]

            if model is not None:
                try:
                    X_test = st.session_state["X_test"]
                    y_test = st.session_state["y_test"]
                    saved_task = st.session_state["task_type"]

                    metrics, results_df, cm = evaluate_trained_model(
                        model, X_test, y_test, saved_task
                    )

                    info = st.session_state["training_info"]
                    info_col1, info_col2, info_col3 = st.columns(3)
                    info_col1.metric("Training rows", f"{info['train_rows']:,}", border=True)
                    info_col2.metric("Testing rows", f"{info['test_rows']:,}", border=True)
                    info_col3.metric("Features used", info["features"], border=True)

                    st.markdown("**Model performance**")
                    metric_cols = st.columns(len(metrics))
                    for col, (metric_name, value) in zip(metric_cols, metrics.items()):
                        col.metric(metric_name, f"{value:.4f}", border=True)

                    res_col, cm_col = st.columns([1.2, 1] if cm is not None else [1, 0.01])

                    with res_col:
                        st.markdown("**Actual vs. predicted**")
                        st.dataframe(
                            results_df,
                            width="stretch",
                            alt="Table comparing actual target values against model predictions",
                        )

                    if saved_task == "classification" and cm is not None:
                        with cm_col:
                            st.markdown("**Confusion matrix**")
                            fig, ax = plt.subplots()
                            ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax)
                            st.pyplot(
                                fig,
                                alt="Confusion matrix of actual versus predicted classes",
                            )
                            plt.close(fig)

                    with st.expander("View model parameters"):
                        st.json(model.get_params())

                    if st.session_state["best_params"] is not None:
                        with st.expander("View optimized parameters", expanded=True):
                            st.json(st.session_state["best_params"])

                    st.markdown("**Export artifacts**")
                    metrics_df = pd.DataFrame({
                        "Metric": list(metrics.keys()),
                        "Value": list(metrics.values()),
                    })

                    metrics_csv = metrics_df.to_csv(index=False).encode("utf-8")
                    predictions_csv = results_df.to_csv(index=False).encode("utf-8")

                    model_buffer = io.BytesIO()
                    joblib.dump(model, model_buffer)
                    model_buffer.seek(0)

                    dl1, dl2, dl3 = st.columns(3)
                    with dl1:
                        st.download_button(
                            label="Download metrics CSV",
                            data=metrics_csv,
                            file_name="model_metrics.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            width="stretch",
                            key="download_metrics",
                        )
                    with dl2:
                        st.download_button(
                            label="Download predictions CSV",
                            data=predictions_csv,
                            file_name="predictions.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            width="stretch",
                            key="download_predictions",
                        )
                    with dl3:
                        st.download_button(
                            label="Download model (.pkl)",
                            data=model_buffer.getvalue(),
                            file_name="best_model.pkl",
                            mime="application/octet-stream",
                            icon=":material/download:",
                            width="stretch",
                            key="download_model",
                        )

                except Exception as error:
                    st.error(f"Evaluation error: {error}")
            else:
                st.info(
                    "Train a model above to view evaluation metrics, plots, and exportable artifacts.",
                    icon=":material/insights:",
                )
