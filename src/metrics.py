
import numpy as np
from sklearn.metrics import d2_tweedie_score, mean_poisson_deviance, mean_squared_error, mean_gamma_deviance, r2_score

#====================================================================
#Metrics
#====================================================================

def _weighted_gini(y: np.ndarray, order_key: np.ndarray, w: np.ndarray) -> float:
    """Weighted Gini from the ordered Lorenz curve, grouping tied keys."""
    total_w = np.sum(w)
    total_wy = np.sum(w * y)
    if total_wy == 0.0:
        return float("nan")

    idx = np.argsort(order_key, kind="mergesort")
    keys_sorted = order_key[idx]
    starts = np.r_[0, np.flatnonzero(keys_sorted[1:] != keys_sorted[:-1]) + 1]

    u = np.r_[0.0, np.cumsum(np.add.reduceat(w[idx], starts)) / total_w]
    v = np.r_[0.0, np.cumsum(np.add.reduceat((w * y)[idx], starts)) / total_wy]
    return float(1.0 - np.sum((u[1:] - u[:-1]) * (v[1:] + v[:-1])))


def compute_glm_metrics(
    y,
    y_pred,
    w,
    family = "poisson",
) -> dict[str, float]:
    """Compute weighted deviance, D^2, A/E, Gini, normalized Gini, MSE, and RMSE."""
    y_arr = np.asarray(y, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    w_arr = np.asarray(w, dtype=float)

    if family == "poisson":
        deviance_key = "poisson_deviance"
        deviance = float(mean_poisson_deviance(y_arr, y_pred_arr, sample_weight=w_arr))
        d2 = float(d2_tweedie_score(y_arr, y_pred_arr, power=1, sample_weight=w_arr))
    elif family == "gamma":
        deviance_key = "gamma_deviance"
        deviance = float(mean_gamma_deviance(y_arr, y_pred_arr, sample_weight=w_arr))
        d2 = float(d2_tweedie_score(y_arr, y_pred_arr, power=2, sample_weight=w_arr))
    else:
        raise ValueError(f"Unsupported family {family!r}. Expected 'poisson' or 'gamma'.")

    ae = float(np.sum(w_arr * y_arr) / np.sum(w_arr * y_pred_arr))
    r2 = r2_score(y, y_pred, sample_weight=w)
    gini = _weighted_gini(y_arr, y_pred_arr, w_arr)
    gini_oracle = _weighted_gini(y_arr, y_arr, w_arr)
    gini_norm = (
        float("nan")
        if np.isnan(gini_oracle) or gini_oracle == 0.0
        else float(gini / gini_oracle)
    )

    mse = float(mean_squared_error(y_arr, y_pred_arr, sample_weight=w_arr))
    rmse = float(np.sqrt(mse))

    return {
        deviance_key: deviance,
        "d2": d2,
        "ae": ae,
        "gini": gini,
        "gini_norm": gini_norm,
        "mse": mse,
        "rmse": rmse,
        "r2": r2
    }


def compute_poisson_metrics(y, y_pred, w) -> dict[str, float]:
    """Compute weighted frequency metrics using Poisson deviance (power=1)."""
    return compute_glm_metrics(y, y_pred, w, family="poisson")


def compute_gamma_metrics(y, y_pred, w) -> dict[str, float]:
    """Compute weighted severity metrics using Gamma deviance (power=2)."""
    return compute_glm_metrics(y, y_pred, w, family="gamma")