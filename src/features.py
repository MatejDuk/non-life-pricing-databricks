import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler

FEATURE_COLS = [
    "BonusMalus",
    "VehAge",
    "DrivAge",
    "Density",
    "VehBrand",
    "VehPower",
    "VehGas",
    "Region",
    "Area",
]
CAT_COLS = ["VehBrand", "VehGas", "Region", "Area"]

#==========================================================================================
#Building frequency database
#==========================================================================================

def build_target_and_features(
    df: pd.DataFrame,
    cap_claims: int | None = None,
    cap_exposure: float | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Stateless prep returning raw (X, y, sample_weight) with no data leakage."""
    data = df.loc[df["Exposure"] > 0].copy()

    #Removing trailing and leading whitespaces 
    for col in CAT_COLS:
        data[col] = data[col].str.strip()

    # Kept optional so you can benchmark raw vs. capped (e.g. 4 and 1.0) later
    if cap_claims is not None:
        data["ClaimNb"] = data["ClaimNb"].clip(upper=cap_claims)
    if cap_exposure is not None:
        data["Exposure"] = data["Exposure"].clip(upper=cap_exposure)

    X = data[FEATURE_COLS].copy()
    w = data["Exposure"].astype(float)
    y = data["ClaimNb"].astype(float) / w  # annualized expected claim rate target

    return X, y, w

#==========================================================================================
#Building severity database
#==========================================================================================

def build_severity_dataset(
    freq_df: pd.DataFrame,
    sev_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    train_ids: set | None = None,
    cap_amount: float | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Join freMTPL2freq and freMTPL2sev on IDpol and return claim-level (X, y, w, ids)."""
    freq = freq_df[["IDpol"] + feature_cols].copy()
    sev = sev_df[["IDpol", "ClaimAmount"]].copy()

    # Keep IDpol types aligned (Spark/Parquet imports can turn IDs into floats)
    freq["IDpol"] = freq["IDpol"].astype("int64")
    sev["IDpol"] = sev["IDpol"].astype("int64")

    # Sanity check: freq should have one row per policy so the join stays 1-to-many
    if not freq["IDpol"].is_unique:
        raise ValueError("freq_df has duplicate IDpol values.")

    # Keep only strictly positive claims (Gamma requires y > 0)
    sev = sev[sev["ClaimAmount"] > 0].copy()

    # Inner join keeps only claims whose policy features exist in freq
    merged = sev.merge(freq, on="IDpol", how="inner")

    # Optional filter (e.g., pass train_ids or test_ids from your frequency split)
    if train_ids is not None:
        merged = merged[merged["IDpol"].isin(train_ids)].copy()

    # Optional fixed cap (if using a quantile, compute it on train claims only)
    if cap_amount is not None:
        merged["ClaimAmount"] = merged["ClaimAmount"].clip(upper=cap_amount)

    X_sev = merged[feature_cols]
    y_sev = merged["ClaimAmount"].astype(float)
    w_sev = pd.Series(1.0, index=merged.index, name="weight")
    ids_sev = merged["IDpol"]

    return X_sev, y_sev, w_sev, ids_sev


