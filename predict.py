"""Command-line crop yield prediction -- no Streamlit or server required.

Loads the trained model directly and predicts from arguments, e.g.:

    python predict.py --crop "Cassava, fresh" --yield-prev 12000 --yield-prev2 11500

Run with no arguments to list available crops (read from crop_yield.db).
"""

import argparse
import os
import sys

import joblib
import pandas as pd

from db import DB_PATH, build_database, get_crop_list
from main import MODEL_PATH


def load_artifact():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"No trained model found at '{MODEL_PATH}'. Run `python main.py` first.")
    return joblib.load(MODEL_PATH)


def predict(crop: str, yield_prev: float, yield_prev2: float) -> float:
    artifact = load_artifact()
    model, scaler, feature_columns = artifact["model"], artifact["scaler"], artifact["feature_columns"]

    row = pd.DataFrame([[0] * len(feature_columns)], columns=feature_columns)
    row["Yield_prev"] = yield_prev
    row["Yield_prev2"] = yield_prev2
    crop_col = f"crop_{crop}"
    if crop_col not in row.columns:
        sys.exit(f"Unknown crop '{crop}'. Run `python predict.py` with no arguments to list valid crops.")
    row[crop_col] = 1

    scaled = scaler.transform(row)
    return model.predict(scaled)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", help="Crop name, exactly as listed (e.g. 'Cassava, fresh')")
    parser.add_argument("--yield-prev", type=float, help="Previous year's yield (kg/ha)")
    parser.add_argument("--yield-prev2", type=float, help="Yield two years ago (kg/ha)")
    args = parser.parse_args()

    if not args.crop:
        if not os.path.exists(DB_PATH):
            build_database()
        print("Available crops:")
        for c in get_crop_list():
            print(f"  {c}")
        return

    if args.yield_prev is None or args.yield_prev2 is None:
        sys.exit("Both --yield-prev and --yield-prev2 are required alongside --crop.")

    prediction = predict(args.crop, args.yield_prev, args.yield_prev2)
    print(f"Predicted yield for {args.crop}: {prediction:,.2f} kg/ha")


if __name__ == "__main__":
    main()
