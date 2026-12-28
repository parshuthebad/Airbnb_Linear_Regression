"""
ML Minor Project 2: Predict New York City Airbnb Prices (Linear Regression)
Student: Parashuram Vaddekunta
Batch: AIML BATCH
Organization: RIVOQUIX LEARNING PRIVATE LIMITED (UNLOX)
Dataset: New York City Airbnb Open Data (AB_NYC_2019.csv from Kaggle)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_PATH = "AB_NYC_2019.csv"
RANDOM_STATE = 42


def main() -> None:
    if not os.path.exists(DATA_PATH):
        print(f"Dataset '{DATA_PATH}' not found. Download AB_NYC_2019.csv from Kaggle.")
        return

    # Step 1: Load and audit
    df = pd.read_csv(DATA_PATH)
    print(f"Shape: {df.shape}")
    print("Columns & Dtypes:\n", df.dtypes)

    missing_pct = (df.isna().sum() / len(df) * 100).round(2)
    print("\nMissing %:\n", missing_pct[missing_pct > 0])

    # Step 2: Data cleaning & missing values
    # Drop last_review (high missingness) and identifier/text columns not useful for baseline linear regression
    drop_cols = [c for c in ["id", "name", "host_id", "host_name", "last_review"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Listings with 0 reviews have NaN reviews_per_month -> impute with 0
    if "reviews_per_month" in df.columns:
        df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)

    # Remove non-positive prices
    df = df[df["price"] > 0].copy()

    # Step 3: Outlier treatment using 95th percentile rule
    price_cap = df["price"].quantile(0.95)
    nights_cap = df["minimum_nights"].quantile(0.95)
    df = df[(df["price"] <= price_cap) & (df["minimum_nights"] <= nights_cap)].copy()
    print(f"Shape after 95th percentile outlier filtering: {df.shape}")

    # Step 4: Feature selection & categorical encoding
    # Drop high-cardinality 'neighbourhood' to avoid Curse of Dimensionality
    if "neighbourhood" in df.columns:
        df = df.drop(columns=["neighbourhood"])

    cat_cols = [c for c in ["neighbourhood_group", "room_type"] if c in df.columns]
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Step 5: Feature-target split & 80/20 train-test split
    X = df_encoded.drop(columns=["price"])
    y = df_encoded["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    # Step 6: Train Linear Regression & evaluate
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: ${mae:.2f}")
    print(f"MSE: {mse:.2f} | RMSE: ${rmse:.2f}")

    # Step 7: Residual analysis plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(y_test, y_pred, alpha=0.35, s=12)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction (45 deg)")
    axes[0].set_title("Actual vs. Predicted Prices")
    axes[0].set_xlabel("Actual Price ($)")
    axes[0].set_ylabel("Predicted Price ($)")
    axes[0].legend()

    residuals = y_test - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.35, s=12)
    axes[1].axhline(0, color="r", linestyle="--", linewidth=2)
    axes[1].set_title("Residuals vs. Predicted Prices")
    axes[1].set_xlabel("Predicted Price ($)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    plt.savefig("airbnb_residual_analysis.png", dpi=150)
    plt.close()
    print("Saved airbnb_residual_analysis.png")


if __name__ == "__main__":
    main()
