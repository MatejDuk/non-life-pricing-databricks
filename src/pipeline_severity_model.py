import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import get_spark
from features import build_severity_dataset, build_target_and_features
from metrics import compute_gamma_metrics
from train import hyper_parameter_tunning, split_train_test, train_glm

# ==============================================================================
# Point MLflow at Databricks
# ==============================================================================
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Users/matej.dukat@gmail.com/non-life-pricing")
print("Tracking URI:", mlflow.get_tracking_uri())


spark = get_spark()
freq_df = spark.table("workspace.nonlife_pricing.frequency_dataset").toPandas()
sev_df = spark.table("workspace.nonlife_pricing.severity_dataset").toPandas()

# Rebuild the exact same policy-level split used in pipeline_frequency_model.py
X_freq, y_freq, w_freq = build_target_and_features(freq_df)
X_freq_train, X_freq_test, _, _, _, _ = split_train_test(
    X_freq,
    y_freq,
    w_freq,
    test_size=0.25,
    random_state=0,
    stratify=True,
)
train_ids = set(freq_df.loc[X_freq_train.index, "IDpol"])
test_ids = set(freq_df.loc[X_freq_test.index, "IDpol"])

X_sev_train, y_sev_train, w_sev_train, ids_sev_train = build_severity_dataset(
    freq_df, sev_df, train_ids=train_ids
)
X_sev_test, y_sev_test, w_sev_test, ids_sev_test = build_severity_dataset(
    freq_df, sev_df, train_ids=test_ids
)

# Preprocessor (unfitted — cloned per fold inside hyper_parameter_tunning)
num_cols = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
cat_cols = ["Area", "VehBrand", "VehGas", "Region"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop",
)

# ==============================================================================
# Severity model — Gamma GLM
# ==============================================================================

# Optuna parameter space
params = {
    "alpha": {"type": "float", "low": 1e-4, "high": 10.0, "log": True},
    "l1_ratio": {"type": "float", "low": 0.0, "high": 1.0},
    "fit_intercept": True,  # swap to {"type": "categorical", "choices": [True, False]} to test both
    "solver": "auto",
    "max_iter": 500,
    "power": 2.0,
    "link": "log",
}

# Run grouped CV tuning on train only (keeps multi-claim policies in the same fold)
result = hyper_parameter_tunning(
    model=train_glm,
    preprocessor=preprocessor,
    X_train=X_sev_train,
    y_train=y_sev_train,
    w_train=w_sev_train,
    params=params,
    k_folds=5,
    n_trials=20,
    run_name="glm_gamma_optuna_cv5_severity_model",
    objective_metric="cv_val_gamma_deviance",
    groups=ids_sev_train,
)

print("Best params:", result["best_params"])
print("Best CV metrics:", result["best_cv_metrics"])
print("Parent run ID:", result["parent_run_id"])
print("Model URI:", result["model_uri"])

# Final holdout check — uncomment once tuning/features are locked in
# pred_sev_test = result["best_model"].predict(X_sev_test)
# test_metrics = compute_gamma_metrics(y_sev_test, pred_sev_test, w_sev_test)
# print("Severity test metrics:", test_metrics)

# ==============================================================================
# Severity model — Poisson GLM
# ==============================================================================

# Optuna parameter space
params = {
    "alpha": {"type": "float", "low": 1e-4, "high": 10.0, "log": True},
    "l1_ratio": {"type": "float", "low": 0.0, "high": 1.0},
    "fit_intercept": True,  # swap to {"type": "categorical", "choices": [True, False]} to test both
    "solver": "auto",
    "max_iter": 500,
    "power": 1.0,
    "link": "log",
}

# Run grouped CV tuning on train only (keeps multi-claim policies in the same fold)
result = hyper_parameter_tunning(
    model=train_glm,
    preprocessor=preprocessor,
    X_train=X_sev_train,
    y_train=y_sev_train,
    w_train=w_sev_train,
    params=params,
    k_folds=5,
    n_trials=20,
    run_name="glm_poisson_optuna_cv5_severity_model",
    objective_metric="cv_val_poisson_deviance",
    groups=ids_sev_train,
)

print("Best params:", result["best_params"])
print("Best CV metrics:", result["best_cv_metrics"])
print("Parent run ID:", result["parent_run_id"])
print("Model URI:", result["model_uri"])

# Final holdout check — uncomment once tuning/features are locked in
# pred_sev_test = result["best_model"].predict(X_sev_test)
# test_metrics = compute_gamma_metrics(y_sev_test, pred_sev_test, w_sev_test)
# print("Severity test metrics:", test_metrics)
