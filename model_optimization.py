from sklearn.model_selection import GridSearchCV


def optimize_model(
    model,
    X_train,
    y_train,
    cv=5,
    task_type="classification"
):

    # Hyperparameter Grid
    if task_type == "classification":

        params = {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [None, 5, 10],
            "feature_selection__k": [3, 5]
        }

        scoring = "accuracy"

    else:

        params = {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [None, 5, 10],
            "feature_selection__k": [3, 5]
        }

        scoring = "r2"

    # Grid Search CV
    grid = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    return {
        "best_model": grid.best_estimator_,
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
        "grid_search": grid
    }