import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from metrics import compute_gamma_metrics, compute_poisson_metrics
from sklearn.base import clone
from sklearn.linear_model import TweedieRegressor
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.pipeline import Pipeline


# ====================================================================
# Train / test split
# ====================================================================

def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    w: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split features, target, and exposure weights into train and test sets."""
    # Split the data while keeping the ratio of zero vs. non-zero claim counts
    strata = (y > 0).astype(int) if stratify else None
    return train_test_split(
        X,
        y,
        w,
        test_size=test_size,
        random_state=random_state,
        stratify=strata,
    )


# ====================================================================
# Tweedie regressor GLM
# ====================================================================

def train_glm(
    X_train,
    y_train,
    w_train,
    X_test,
    y_test,
    w_test,
    preprocessor=None,
    alpha: float = 1.0,
    l1_ratio: float = 0.0,
    fit_intercept: bool = True,
    solver: str = "auto",
    max_iter: int = 500,
    power: float = 1, #1 = poisson, 2 = gamma
    link: str = "log"
) -> dict:
    
    glm = TweedieRegressor(
        alpha=alpha,
        l1_ratio=l1_ratio,
        fit_intercept=fit_intercept,
        solver=solver,
        max_iter=max_iter,
        power = power,
        link = link
    )

    if preprocessor is not None:
        model = Pipeline([("preprocessor", preprocessor), ("model", glm)])
        model.fit(X_train, y_train, model__sample_weight=w_train)
    else:
        model = glm
        model.fit(X_train, y_train, sample_weight=w_train)

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    if power == 1:
        train_metrics = compute_poisson_metrics(y_train, pred_train, w_train)
        test_metrics = compute_poisson_metrics(y_test, pred_test, w_test)
    elif power == 2:
        train_metrics = compute_gamma_metrics(y_train, pred_train, w_train)
        test_metrics = compute_gamma_metrics(y_test, pred_test, w_test)
    else:
        raise ValueError(
            f"Unsupported power={power!r}. Expected 1 (Poisson) or 2 (Gamma)."
    )
    return {
        "model": model,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


# ====================================================================
# Hyperparameter tunning
# ====================================================================

def hyper_parameter_tunning(
    model,
    preprocessor,
    X_train,
    y_train,
    w_train,
    params: dict,
    k_folds: int,
    n_trials: int = 20,
    run_name: str = "glm_optuna_study",
    objective_metric: str = "cv_val_poisson_deviance",
    groups=None,
) -> dict:
    """Run Optuna CV tuning with MLflow parent/child logging and refit the winner."""
    y_arr = np.asarray(y_train, dtype=float)
    w_arr = np.asarray(w_train, dtype=float)

    # Keep multi-claim policies inside the same fold when `groups` (e.g. IDpol) is passed
    if groups is not None:
        groups_arr = np.asarray(groups)
        if len(groups_arr) != len(X_train):
            raise ValueError(
                f"Length mismatch: groups has {len(groups_arr)} rows, "
                f"X_train has {len(X_train)}."
            )
        kf = GroupKFold(n_splits=k_folds, shuffle=True, random_state=42)
        splits = list(kf.split(X_train, groups=groups_arr))
    else:
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        splits = list(kf.split(X_train))

    def objective(trial):
        # 1. Build trial parameters from the `params` dictionary
        trial_params = {}
        for name, spec in params.items():
            if not isinstance(spec, dict):
                trial_params[name] = spec
                continue

            p_type = spec["type"]
            if p_type == "float":
                trial_params[name] = trial.suggest_float(
                    name,
                    spec["low"],
                    spec["high"],
                    step=spec.get("step"),
                    log=spec.get("log", False),
                )
            elif p_type == "int":
                trial_params[name] = trial.suggest_int(
                    name,
                    spec["low"],
                    spec["high"],
                    step=spec.get("step", 1),
                    log=spec.get("log", False),
                )
            elif p_type == "categorical":
                trial_params[name] = trial.suggest_categorical(
                    name,
                    spec["choices"],
                )
            else:
                raise ValueError(f"Unsupported type '{p_type}' for param '{name}'.")

        # 2. Cross-validation loop collecting every metric on each fold
        train_fold_metrics = []
        val_fold_metrics = []

        for tr_idx, va_idx in splits:
            X_tr = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
            X_va = X_train.iloc[va_idx] if hasattr(X_train, "iloc") else X_train[va_idx]
            y_tr, y_va = y_arr[tr_idx], y_arr[va_idx]
            w_tr, w_va = w_arr[tr_idx], w_arr[va_idx]

            fold_preprocessor = clone(preprocessor) if preprocessor is not None else None

            res = model(
                X_tr, y_tr, w_tr,
                X_va, y_va, w_va,
                preprocessor=fold_preprocessor,
                **trial_params,
            )
            train_fold_metrics.append(res["train_metrics"])
            val_fold_metrics.append(res["test_metrics"])

        # 3. Average every metric across folds
        avg_metrics = {}
        for metric_name in train_fold_metrics[0].keys():
            values = [fold[metric_name] for fold in train_fold_metrics]
            avg_metrics[f"cv_train_{metric_name}"] = float(np.mean(values))

        for metric_name in val_fold_metrics[0].keys():
            values = [fold[metric_name] for fold in val_fold_metrics]
            avg_metrics[f"cv_val_{metric_name}"] = float(np.mean(values))

        if objective_metric not in avg_metrics:
            raise KeyError(
                f"objective_metric '{objective_metric}' not found. "
                f"Available metrics: {sorted(avg_metrics.keys())}"
            )

        # 4. Attach results to the trial and log as a nested child run
        trial.set_user_attr("cv_metrics", avg_metrics)
        trial.set_user_attr("trial_params", trial_params)

        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(trial_params)
            mlflow.log_param("k_folds", k_folds)
            mlflow.log_metrics(avg_metrics)

        return avg_metrics[objective_metric]

    # 5. Create Optuna study, run trials under one parent run, and refit winner
    study = optuna.create_study(direction="minimize")

    with mlflow.start_run(run_name=run_name) as parent_run:
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_trial.user_attrs["trial_params"]
        best_cv_metrics = study.best_trial.user_attrs["cv_metrics"]

        final_preprocessor = clone(preprocessor) if preprocessor is not None else None
        final_res = model(
            X_train, y_arr, w_arr,
            X_train, y_arr, w_arr,
            preprocessor=final_preprocessor,
            **best_params,
        )
        best_model = final_res["model"]

        mlflow.log_params(best_params)
        mlflow.log_params(
            {
                "k_folds": k_folds,
                "n_trials": n_trials,
                "best_trial_number": study.best_trial.number,
                "objective_metric": objective_metric,
                "grouped_cv": groups is not None,
            }
        )
        mlflow.log_metrics(best_cv_metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
        )

        parent_run_id = parent_run.info.run_id

    return {
        "best_model": best_model,
        "best_params": best_params,
        "best_cv_metrics": best_cv_metrics,
        "study": study,
        "parent_run_id": parent_run_id,
        "model_uri": model_info.model_uri,
    }