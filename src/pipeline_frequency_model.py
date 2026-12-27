import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import get_spark
from features import build_target_and_features
from train import hyper_parameter_tunning, split_train_test, train_glm

# ==============================================================================
# Point MLflow at Databricks
# ==============================================================================
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Users/matej.dukat@gmail.com/non-life-pricing")
print("Tracking URI:", mlflow.get_tracking_uri())


spark = get_spark()
freq_df = spark.table("workspace.nonlife_pricing.frequency_dataset").toPandas()

# Split once into train and test (keep these args identical to pipeline_severity_model.py)
X, y, w = build_target_and_features(freq_df)
X_train, X_test, y_train, y_test, w_train, w_test = split_train_test(
    X,
    y,
    w,
    test_size=0.25,
    random_state=0,
    stratify=True,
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
# Frequency model — Poisson GLM
# ==============================================================================

# Optuna parameter space
params = {
    "alpha": {"type": "float", "low": 1e-6, "high": 1.0, "log": True},
    "l1_ratio": {"type": "float", "low": 0.0, "high": 1.0},
    "fit_intercept": True,  # swap to {"type": "categorical", "choices": [True, False]} to test both
    "solver": "auto",
    "max_iter": 500,
    "power": 1.0,
    "link": "log"
}

# Run CV tuning and log parent + nested child runs
result = hyper_parameter_tunning(
    model=train_glm,
    preprocessor=preprocessor,
    X_train=X_train,
    y_train=y_train,
    w_train=w_train,
    params=params,
    k_folds=5,
    n_trials=20,
    run_name="glm_poisson_optuna_cv5_frequency_model",
    objective_metric="cv_val_poisson_deviance",
)

print("Best params:", result["best_params"])
print("Best CV metrics:", result["best_cv_metrics"])
print("Parent run ID:", result["parent_run_id"])
print("Model URI:", result["model_uri"])

# Final holdout check — uncomment once tuning/features are locked in
# pred_test = result["best_model"].predict(X_test)
# test_metrics = compute_poisson_metrics(y_test, pred_test, w_test)
# print("Frequency test metrics:", test_metrics)


