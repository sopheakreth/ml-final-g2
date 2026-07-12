"""Cambodia crop yield prediction pipeline.

Loads FAOSTAT crop production data, engineers features, trains a Linear
Regression model, and reports evaluation metrics.
"""

import matplotlib
matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = "FAOSTAT_data_en_7-12-2026.csv"
MODEL_PATH = "model.joblib"
TEST_YEAR_CUTOFF = 2015  # train on years before this, test on years from this on


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[["Item", "Element", "Year", "Value"]]
    wide = df.pivot_table(
        index=["Item", "Year"], columns="Element", values="Value"
    ).reset_index()
    wide = wide.dropna(subset=["Yield"])
    return wide


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Item", "Year"]).copy()
    df["Yield_prev"] = df.groupby("Item")["Yield"].shift(1)
    df["Yield_prev2"] = df.groupby("Item")["Yield"].shift(2)
    df = df.dropna(subset=["Yield_prev", "Yield_prev2"])
    df = pd.get_dummies(df, columns=["Item"], prefix="crop")
    return df


def split_data(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in ("Yield", "Year")]
    train = df[df["Year"] < TEST_YEAR_CUTOFF]
    test = df[df["Year"] >= TEST_YEAR_CUTOFF]
    X_train, y_train = train[feature_cols], train["Yield"]
    X_test, y_test = test[feature_cols], test["Yield"]
    return X_train, X_test, y_train, y_test


def evaluate(y_test, predictions):
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"Linear Regression   MAE={mae:10.2f}  MSE={mse:14.2f}  R2={r2:6.3f}")
    return {"mae": mae, "mse": mse, "r2": r2}


def plot_predictions(y_test, predictions, out_path="predictions.png"):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_test, color="black", s=10, label="Ideal", alpha=0.3)
    plt.scatter(y_test, predictions, color="tab:blue", s=10, label="Linear Regression", alpha=0.6)
    plt.xlabel("Actual yield (kg/ha)")
    plt.ylabel("Predicted yield (kg/ha)")
    plt.title("Actual vs Predicted Crop Yield")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"\nSaved prediction plot to {out_path}")


def save_model(model, scaler, feature_columns, path=MODEL_PATH):
    joblib.dump({"model": model, "scaler": scaler, "feature_columns": feature_columns}, path)
    print(f"Saved model to {path}")


def main():
    raw = load_data(DATA_PATH)
    features = engineer_features(raw)
    X_train, X_test, y_train, y_test = split_data(features)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}\n")

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    evaluate(y_test, predictions)
    plot_predictions(y_test, predictions)
    save_model(model, scaler, list(X_train.columns))


if __name__ == "__main__":
    main()
