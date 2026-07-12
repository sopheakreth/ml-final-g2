"""Exploratory data analysis for the Cambodia crop yield dataset.

Generates a handful of charts into the eda/ folder to help understand
yield trends, distribution, and year-over-year correlation.
"""

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from main import DATA_PATH, engineer_features, load_data

OUT_DIR = "eda"
TOP_N = 5


def plot_yield_trends(df, out_dir):
    top_crops = df.groupby("Item")["Yield"].mean().sort_values(ascending=False).head(TOP_N).index
    plt.figure(figsize=(9, 6))
    for crop in top_crops:
        subset = df[df["Item"] == crop].sort_values("Year")
        plt.plot(subset["Year"], subset["Yield"], marker="o", markersize=2, label=crop)
    plt.xlabel("Year")
    plt.ylabel("Yield (kg/ha)")
    plt.title(f"Yield Over Time — Top {TOP_N} Crops by Average Yield")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "yield_trends.png"))
    plt.close()


def plot_yield_distribution(df, out_dir):
    plt.figure(figsize=(8, 6))
    sns.histplot(df["Yield"], bins=40, kde=True)
    plt.xlabel("Yield (kg/ha)")
    plt.title("Distribution of Crop Yield")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "yield_distribution.png"))
    plt.close()


def plot_top_crops_by_yield(df, out_dir):
    avg_yield = df.groupby("Item")["Yield"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 6))
    sns.barplot(x=avg_yield.values, y=avg_yield.index, hue=avg_yield.index, legend=False, palette="viridis")
    plt.xlabel("Average yield (kg/ha)")
    plt.ylabel("Crop")
    plt.title("Top 10 Crops by Average Yield")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "top_crops_by_yield.png"))
    plt.close()


def plot_correlation_heatmap(features_df, out_dir):
    corr = features_df[["Year", "Yield", "Yield_prev", "Yield_prev2"]].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"))
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data(DATA_PATH)
    features_df = engineer_features(df)

    plot_yield_trends(df, OUT_DIR)
    plot_yield_distribution(df, OUT_DIR)
    plot_top_crops_by_yield(df, OUT_DIR)
    plot_correlation_heatmap(features_df, OUT_DIR)

    print(f"Saved EDA charts to {OUT_DIR}/")


if __name__ == "__main__":
    main()
