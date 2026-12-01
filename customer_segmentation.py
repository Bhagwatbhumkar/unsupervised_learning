"""
Customer Segmentation using K-Means Clustering (Unsupervised Learning)

Steps:
1. Load data (CSV if provided, otherwise generate sample customer data)
2. Explore and preprocess (scaling)
3. Choose number of clusters (Elbow method + Silhouette score)
4. Train K-Means and profile each cluster
5. Visualize clusters in 2D using PCA
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save plots without needing a display window
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
IMAGES_DIR = "images"
os.makedirs(IMAGES_DIR, exist_ok=True)


def load_data(csv_path="Mall_Customers.csv"):
    """Use a real CSV if present, else generate sample customer data."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = df.rename(
            columns={
                "Annual Income (k$)": "AnnualIncome",
                "Spending Score (1-100)": "SpendingScore",
            }
        )
        print(f"Loaded dataset from {csv_path}")
        return df[["Age", "AnnualIncome", "SpendingScore"]]

    print("CSV not found - generating sample customer data")
    rng = np.random.default_rng(RANDOM_STATE)
    groups = [
        (25, 30, 75, 60),   # young, low income, high spending
        (45, 85, 20, 60),   # older, high income, low spending
        (32, 90, 80, 60),   # high income, high spending
        (50, 30, 20, 60),   # low income, low spending
        (40, 55, 50, 80),   # average customers
    ]
    frames = []
    for age, income, spend, n in groups:
        frames.append(
            pd.DataFrame(
                {
                    "Age": rng.normal(age, 5, n).clip(18, 70),
                    "AnnualIncome": rng.normal(income, 8, n).clip(10, 140),
                    "SpendingScore": rng.normal(spend, 8, n).clip(1, 100),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).round(1)


def find_best_k(X_scaled, k_range=range(2, 11)):
    """Plot elbow (inertia) and silhouette scores for each k."""
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(list(k_range), silhouettes, marker="o", color="green")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/elbow_silhouette.png", dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    print(f"Best k by silhouette score: {best_k} (score = {max(silhouettes):.3f})")
    return best_k


def main():
    df = load_data()
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nSummary statistics:")
    print(df.describe().round(2))

    # Scale features so each one contributes equally to distance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    # Choose k
    best_k = find_best_k(X_scaled)

    # Train final model
    model = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    df["Cluster"] = model.fit_predict(X_scaled)

    # Profile clusters
    print("\nCluster profile (average values):")
    profile = df.groupby("Cluster").mean().round(1)
    profile["Customers"] = df["Cluster"].value_counts().sort_index()
    print(profile)

    # PCA for 2D visualization
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=df["Cluster"], cmap="viridis", s=35)
    plt.title("Customer Segments (PCA 2D view)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(*scatter.legend_elements(), title="Cluster")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/clusters_pca.png", dpi=150)
    plt.close()

    # Income vs Spending view (easy to explain)
    plt.figure(figsize=(7, 5))
    plt.scatter(df["AnnualIncome"], df["SpendingScore"], c=df["Cluster"], cmap="viridis", s=35)
    plt.title("Annual Income vs Spending Score by Cluster")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/income_vs_spending.png", dpi=150)
    plt.close()

    df.to_csv("customer_segments.csv", index=False)
    print("\nSaved: customer_segments.csv and plots in the images/ folder")


if __name__ == "__main__":
    main()
