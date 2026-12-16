
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ==========================================
# PROJECT SETTINGS
# ==========================================

# Find the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Original dataset.
DATA_PATH = PROJECT_ROOT / "urbandata.csv"

# Cleaned dataset output.
CLEANED_DATA_PATH = PROJECT_ROOT / "urbandata_cleaned.csv"


# The ten predictors used by the models.
FEATURES = [
    "material_flexibility",
    "structural_mass_ratio",
    "recent_precipitation",
    "infrastructure_age",
    "surface_debris",
    "vibration_exposure",
    "asset_density",
    "inspection_season",
    "inspection_window",
    "moisture_stress"
]

NUMERICAL_FEATURES = [
    "material_flexibility",
    "structural_mass_ratio",
    "recent_precipitation",
    "infrastructure_age",
    "surface_debris",
    "vibration_exposure",
    "asset_density",
    "moisture_stress"
]

CATEGORICAL_FEATURES = [
    "inspection_season",
    "inspection_window"
]


# ==========================================
# LOAD AND PREPARE THE DATA
# ==========================================

def load_and_prepare_data(random_state=42):

    print("\nDATA LOADING AND PREPARATION")
    print("============================")

    # 1. Load the original tab-separated dataset.
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, sep="\t")

    print(f"Original dataset shape: {df.shape}")

    # Check that all required columns exist.
    required_columns = FEATURES + ["failure"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # 2. Create a separate copy for cleaning.
    df_clean = df.copy()

    # Correct categorical spelling errors.
    df_clean["inspection_season"] = (
        df_clean["inspection_season"]
        .replace("sumer", "summer")
    )

    df_clean["inspection_window"] = (
        df_clean["inspection_window"]
        .replace("morni7ng", "morning")
    )

    # 3. Identify the two suspicious readings.
    outlier_mask = np.isclose(
        df_clean["material_flexibility"],
        91.157913,
        atol=0.000001,
        rtol=0
    )

    suspicious_count = int(outlier_mask.sum())

    # Replace suspicious readings with missing values.
    df_clean.loc[
        outlier_mask,
        "material_flexibility"
    ] = np.nan

    print(f"Suspicious readings identified: {suspicious_count}")

    # Save the cleaned dataset.
    df_clean.to_csv(
        CLEANED_DATA_PATH,
        index=False
    )

    print(f"Cleaned dataset saved: {CLEANED_DATA_PATH.name}")
    print(f"Cleaned dataset shape: {df_clean.shape}")

    # 4. Separate predictors and target.
    X = df_clean[FEATURES].copy()
    y = df_clean["failure"].copy()

    # Exclude inspector_id from the predictors.
    print(f"Number of predictors: {len(FEATURES)}")
    print("Target variable: failure")

    # 5. Create a stratified training/test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=320,
        test_size=136,
        stratify=y,
        random_state=random_state
    )

    print("\nDATA SPLIT")
    print("==========")
    print(f"Training records: {len(X_train)}")
    print(f"Test records: {len(X_test)}")

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    # Return the data needed by the other modules.
    return {
        "original_data": df,
        "cleaned_data": df_clean,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES
    }
