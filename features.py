"""Feature engineering shared by train.py and app.py.

Both files import from here, so the app always builds features
exactly the way the model saw them during training.
"""

ASSET_COLS = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

# The order matters: the model expects the columns in this order.
MODEL_FEATURES = [
    "dti_ratio",
    "cibil_score",
    "total_assets_value",
    "asset_to_loan_ratio",
    "income_per_dependent",
    "loan_to_income_dep_ratio",
    "loan_term",
    "annual_payment",
]


def build_features(df):
    """Turn raw application columns into the 8 model features."""
    df = df.copy()
    df["dti_ratio"] = df["loan_amount"] / (df["income_annum"] + 1e-5)
    df["total_assets_value"] = df[ASSET_COLS].sum(axis=1)
    df["asset_to_loan_ratio"] = df["total_assets_value"] / (df["loan_amount"] + 1e-5)
    df["income_per_dependent"] = df["income_annum"] / (df["dependents"] + 1)
    df["loan_to_income_dep_ratio"] = df["loan_amount"] / (
        df["income_per_dependent"] + 1e-5
    )
    df["annual_payment"] = df["loan_amount"] / df["loan_term"]
    return df[MODEL_FEATURES]
