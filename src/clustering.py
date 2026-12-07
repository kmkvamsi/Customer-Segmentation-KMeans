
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

RANDOM_STATE = 42


def load_customer_data():

    df = pd.read_csv(INPUT_PATH, index_col="CustomerID")

    print("Customer data loaded:", df.shape)

    return df


def preprocess_features(df):

    features = df[["Recency", "Frequency", "Monetary"]].copy()

    # Reduce skewness using log transformation
    features = np.log1p(features)

    # Standardize features
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    return scaled_features


def find_optimal_k(scaled_features):

    inertia_values = []
    silhouette_scores = []

    k_values = range(2, 11)

    for k in k_values:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = model.fit_predict(scaled_features)

        inertia_values.append(model.inertia_)

        score = silhouette_score(scaled_features, labels)
        silhouette_scores.append(score)

        print(f"K={k}, Inertia={model.inertia_:.2f}, "
              f"Silhouette Score={score:.4f}")

    # Elbow plot
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), inertia_values, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / "elbow_method.png")
    plt.close()

    # Silhouette plot
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), silhouette_scores, marker="o")
    plt.title("Silhouette Score Analysis")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / "silhouette_scores.png")
    plt.close()


def train_model(scaled_features, k=4):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    labels = model.fit_predict(scaled_features)

    return model, labels


def run_clustering():

    df = load_customer_data()

    scaled_features = preprocess_features(df)

    print("\nFinding optimal number of clusters...\n")

    find_optimal_k(scaled_features)

    # Initial choice; we will verify this against the evaluation plots
    optimal_k = 4

    model, labels = train_model(scaled_features, optimal_k)

    df["Cluster"] = labels

    score = silhouette_score(scaled_features, labels)

    print("\nFinal Model Results")
    print("-" * 40)
    print("Number of clusters:", optimal_k)
    print("Silhouette Score:", round(score, 4))

    print("\nCustomers in each cluster:")
    print(df["Cluster"].value_counts().sort_index())

    df.to_csv(OUTPUT_PATH)

    print("\nSegmented customer data saved:", OUTPUT_PATH)


if __name__ == "__main__":

    run_clustering()
