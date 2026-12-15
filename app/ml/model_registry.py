
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def get_classification_models():
    """
    Return predefined classification models.
    Each call creates fresh estimator instances.
    """

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5,
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            random_state=42,
        ),
    }


def get_regression_models():
    """
    Return predefined regression models.
    Each call creates fresh estimator instances.
    """

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsRegressor(
            n_neighbors=5,
        ),
        "Support Vector Regression": SVR(
            kernel="rbf",
        ),
    }


def get_models(task_type):
    """
    Return models based on the detected ML task.
    """

    if task_type == "classification":
        return get_classification_models()

    if task_type == "regression":
        return get_regression_models()

    raise ValueError(
        "Unsupported task type. Choose classification or regression."
    )


def get_selected_models(task_type, candidate_models=None):
    """Return fresh registered models, optionally restricted to a plan list."""
    registered_models = get_models(task_type)
    if candidate_models is None:
        return registered_models

    if not isinstance(candidate_models, list) or not candidate_models:
        raise ValueError("Candidate model selection must be a non-empty list.")
    if any(not isinstance(name, str) for name in candidate_models):
        raise ValueError("Candidate model identifiers must be strings.")
    if len(candidate_models) != len(set(candidate_models)):
        raise ValueError("Candidate model selection contains duplicates.")

    unsupported = set(candidate_models) - set(registered_models)
    if unsupported:
        raise ValueError(
            f"Unsupported candidate model(s) for {task_type}: "
            f"{sorted(unsupported)}"
        )

    return {
        model_name: registered_models[model_name]
        for model_name in candidate_models
    }
