
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "outputs" / "segmented_customers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

SEGMENTS = {
    0: "Champions",
    1: "Inactive Customers",
    2: "Recent Customers",
    3: "Potential Loyal Customers"
}


def analyze_clusters():

    df = pd.read_csv(INPUT_PATH, index_col="CustomerID")
    df["Segment"] = df["Cluster"].map(SEGMENTS)

    df.to_csv(OUTPUT_DIR / "customer_segments_named.csv")

    summary = df.groupby("Cluster").agg({
        "Recency": ["mean", "median"],
        "Frequency": ["mean", "median"],
        "Monetary": ["mean", "median"],
        "Cluster": "count"
    })

    summary.columns = [
        "Avg_Recency", "Median_Recency",
        "Avg_Frequency", "Median_Frequency",
        "Avg_Monetary", "Median_Monetary",
        "Customer_Count"
    ]

    summary.to_csv(OUTPUT_DIR / "cluster_summary.csv")

    print("\nCUSTOMER SEGMENT ANALYSIS")
    print("=" * 65)
    print(summary.round(2))

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Segment", order=SEGMENTS.values())
    plt.title("Customer Distribution by Segment")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_distribution.png")
    plt.close()

    features = ["Recency", "Frequency", "Monetary"]

    for feature in features:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Segment", y=feature, order=SEGMENTS.values())
        plt.title(f"{feature} by Customer Segment")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{feature.lower()}_comparison.png")
        plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Frequency",
        y="Monetary",
        hue="Segment"
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Customer Segments")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_scatter.png")
    plt.close()

    print("\nVisualization completed!")
    print("Named customer dataset, cluster summary and charts saved in outputs/")


if __name__ == "__main__":
    analyze_clusters()
