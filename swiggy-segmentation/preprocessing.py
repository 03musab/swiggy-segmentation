"""
preprocessing.py
================
Handles all data loading, cleaning, feature engineering, and scaling
for the Swiggy Customer Segmentation project.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_data(filepath: str = "data.csv") -> pd.DataFrame:
    """Load raw dataset from CSV.
    
    Resolves relative paths against this script's directory so the app works
    correctly both locally and on Streamlit Cloud (where CWD ≠ script dir).
    """
    if not os.path.isabs(filepath):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(script_dir, filepath)
    df = pd.read_csv(filepath)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. HANDLE MISSING VALUES
# ─────────────────────────────────────────────────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    - Numeric columns  → median imputation
    - Categorical cols → mode imputation
    """
    df = df.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-relevant features for food delivery segmentation:
    - SpendPerOrder   : TotalSpend / OrderFrequency  (AvgOrderValue proxy)
    - OrderScore      : Normalized composite of frequency + spend + recency
    - EngagementScore : Discount + PromoCode usage
    - RecencyScore    : inverted DaysSinceLastOrder (higher = more recent)
    """
    df = df.copy()

    # Guard against division by zero
    df["SpendPerOrder"] = np.where(
        df["OrderFrequency"] > 0,
        df["TotalSpend"] / df["OrderFrequency"],
        0
    )

    # Recency score — invert so higher = more recent
    max_days = df["DaysSinceLastOrder"].max()
    df["RecencyScore"] = max_days - df["DaysSinceLastOrder"]

    # Engagement score
    df["EngagementScore"] = df["DiscountUsed"] + (df["PromoCode"] / df["PromoCode"].max())

    # Composite OrderScore (simple rank-based)
    df["OrderScore"] = (
        0.4 * (df["OrderFrequency"] / df["OrderFrequency"].max()) +
        0.4 * (df["TotalSpend"] / df["TotalSpend"].max()) +
        0.2 * (df["RecencyScore"] / df["RecencyScore"].max())
    )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. ENCODE CATEGORICAL FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode categorical columns for modelling."""
    df = df.copy()
    le = LabelEncoder()
    cat_cols = ["City", "CuisinePreference", "DeviceType", "PaymentMethod"]
    for col in cat_cols:
        if col in df.columns:
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. SELECT FEATURES & SCALE
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "OrderFrequency",
    "AvgOrderValue",
    "TotalSpend",
    "DaysSinceLastOrder",
    "RatingGiven",
    "DiscountUsed",
    "PromoCode",
    "SpendPerOrder",
    "RecencyScore",
    "EngagementScore",
    "OrderScore",
]


def scale_features(df: pd.DataFrame, save_scaler: bool = True) -> tuple:
    """
    Select modelling features and apply StandardScaler.
    Returns:
        X_scaled : np.ndarray
        scaler   : fitted StandardScaler
        feature_df: DataFrame of selected features
    """
    feature_df = df[FEATURE_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_df)

    if save_scaler:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        joblib.dump(scaler, os.path.join(script_dir, "scaler.pkl"))

    return X_scaled, scaler, feature_df


# ─────────────────────────────────────────────────────────────────────────────
# 6. FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_preprocessing_pipeline(filepath: str = "data.csv") -> tuple:
    """
    End-to-end preprocessing pipeline.
    Returns:
        df_processed : cleaned + engineered DataFrame
        X_scaled     : scaled feature matrix
        scaler       : fitted StandardScaler
        feature_df   : raw (unscaled) selected features
    """
    df = load_data(filepath)
    df = handle_missing_values(df)
    df = engineer_features(df)
    df = encode_categoricals(df)
    X_scaled, scaler, feature_df = scale_features(df)
    return df, X_scaled, scaler, feature_df


if __name__ == "__main__":
    df, X_scaled, scaler, feature_df = run_preprocessing_pipeline()
    print(f"✅ Preprocessing complete.")
    print(f"   Shape: {df.shape}")
    print(f"   Features used: {FEATURE_COLS}")
    print(f"   Missing values remaining: {df.isnull().sum().sum()}")
    print(df.head(3))
