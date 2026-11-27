from app.ml.preparation import (
    detect_task_type,
    validate_task_choice,
    prepare_dataset,
    split_train_test,
    analyze_numeric_features,
    analyze_categorical_features,
)

from app.ml.dataset_intelligence import build_dataset_intelligence


def prepare_workflow_context(
    df,
    target_column,
    selected_task_type=None,
):
    """Prepare dataset information required by the Experiment Planner."""

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    # 1. Detect task type.
    detected_task_type = detect_task_type(
        df,
        target_column,
    )

    if detected_task_type == "uncertain":
        if selected_task_type is None:
            raise ValueError(
                "Task type is uncertain. Please select classification "
                "or regression explicitly."
            )

        task_type = validate_task_choice(selected_task_type)

    else:
        task_type = detected_task_type

        if selected_task_type is not None:
            selected_task_type = validate_task_choice(
                selected_task_type
            )

            if selected_task_type != detected_task_type:
                raise ValueError(
                    f"Detected task type is '{detected_task_type}', "
                    f"but '{selected_task_type}' was selected."
                )

    # 2. Prepare features and target.
    X, y, excluded_features = prepare_dataset(
        df,
        target_column,
    )

    # 3. Split dataset.
    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # 4. Analyze training features.
    numerical_analysis = analyze_numeric_features(X_train)

    categorical_analysis = analyze_categorical_features(
        X_train,
    )

    # 5. Build Dataset Intelligence.
    dataset_intelligence = build_dataset_intelligence(
        df=df,
        target_column=target_column,
        task_type=task_type,
        X_train=X_train,
        y_train=y_train,
        numerical_analysis=numerical_analysis,
        categorical_analysis=categorical_analysis,
        excluded_features=excluded_features,
    )

    return {
        "task_type": task_type,
        "dataset_intelligence": dataset_intelligence,
        "numerical_analysis": numerical_analysis,
        "categorical_analysis": categorical_analysis,
        "excluded_features": excluded_features,
    }
