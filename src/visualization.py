
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "outputs" / "segmented_customers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

sns.set_theme(style="whitegrid")


def analyze_clusters():

    df = pd.read_csv(INPUT_PATH)

    # Assign business-friendly segment names
    segment_names = {
        0: "Champions",
        1: "Inactive Customers",
        2: "Recent Customers",
        3: "Potential Loyal Customers"
    }

    df["Segment"] = df["Cluster"].map(segment_names)

    df.to_csv(
        OUTPUT_DIR / "customer_segments_named.csv",
        index=False
    )

    # Calculate cluster statistics
    summary = df.groupby("Cluster").agg({
        "Recency": ["mean", "median"],
        "Frequency": ["mean", "median"],
        "Monetary": ["mean", "median"],
        "Cluster": "count"
    })

    summary.columns = [
        "Avg_Recency",
        "Median_Recency",
        "Avg_Frequency",
        "Median_Frequency",
        "Avg_Monetary",
        "Median_Monetary",
        "Customer_Count"
    ]

    print("\nCUSTOMER SEGMENT ANALYSIS")
    print("=" * 65)
    print(summary.round(2))

    # Save cluster summary
    summary.to_csv(OUTPUT_DIR / "cluster_summary.csv")

    # 1. Customer distribution
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Segment",
        hue="Segment",
        palette="viridis",
        legend=False
    )

    plt.title("Customer Distribution Across Segments")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_distribution.png")
    plt.close()

    # 2. RFM feature comparison
    rfm_features = ["Recency", "Frequency", "Monetary"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for i, feature in enumerate(rfm_features):

        sns.boxplot(
            data=df,
            x="Segment",
            y=feature,
            hue="Segment",
            palette="viridis",
            legend=False,
            ax=axes[i],
            showfliers=False
        )

        axes[i].set_title(f"{feature} by Segment")
        axes[i].tick_params(axis="x", rotation=90)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rfm_cluster_comparison.png")
    plt.close()

    # 3. Customer segmentation scatter plot
    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=df,
        x="Frequency",
        y="Monetary",
        hue="Segment",
        palette="viridis",
        alpha=0.7
    )

    plt.xscale("log")
    plt.yscale("log")

    plt.title("Customer Segmentation: Frequency vs Monetary")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_segments.png")
    plt.close()

    print("\nVisualization completed!")
    print("Named customer dataset, cluster summary and charts saved in outputs/")


if __name__ == "__main__":
    analyze_clusters()
