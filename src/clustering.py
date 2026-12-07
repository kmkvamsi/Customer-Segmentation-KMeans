
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "outputs" / "customer_rfm.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "segmented_customers.csv"


def run_clustering():

    # Load customer data
    df = pd.read_csv(INPUT_PATH, index_col="CustomerID")

    # Select RFM features
    X = df[["Recency", "Frequency", "Monetary"]]

    # Reduce skewness
    X = np.log1p(X)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Evaluate different cluster counts
    inertia = []
    silhouette_scores = []

    for k in range(2, 11):

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)

        inertia.append(model.inertia_)

        score = silhouette_score(X_scaled, labels)
        silhouette_scores.append(score)

        print(f"K = {k}, Silhouette Score = {score:.4f}")

    # Elbow Method graph
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, 11), inertia, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.savefig(BASE_DIR / "outputs" / "elbow_method.png")
    plt.close()

    # Silhouette Score graph
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, 11), silhouette_scores, marker="o")
    plt.title("Silhouette Score")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.savefig(BASE_DIR / "outputs" / "silhouette_scores.png")
    plt.close()

    # Final model with four clusters
    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["Cluster"] = model.fit_predict(X_scaled)

    final_score = silhouette_score(X_scaled, df["Cluster"])

    print("\nFinal Model Results")
    print("-------------------")
    print("Number of Clusters: 4")
    print("Silhouette Score:", round(final_score, 4))

    print("\nCustomers in Each Cluster:")
    print(df["Cluster"].value_counts().sort_index())

    # Save results
    df.to_csv(OUTPUT_PATH)

    print("\nCustomer segmentation completed!")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    run_clustering()
