
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine

# Create results folder
os.makedirs("results", exist_ok=True)

print("========== B1: LOAD WINE DATASET ==========")

# Load dataset
wine = load_wine(as_frame=True)

# Features: 13 chemical measurements
X = wine.data

# Labels: set aside until B6
cultivar = wine.target

# Print dataset description
print("\nDATASET DESCRIPTION:")
print(wine.DESCR)

# Basic information
print("\nDATASET SHAPE:")
print(X.shape)

print("\nFEATURE NAMES:")
print(X.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(X.head())

# Descriptive statistics
print("\nDESCRIPTIVE STATISTICS:")
print(X.describe())

# Standard deviations and ranges
print("\nSTANDARD DEVIATIONS:")
print(X.std().sort_values(ascending=False))

print("\nNUMERICAL RANGES:")
print((X.max() - X.min()).sort_values(ascending=False))

print("\nB1 COMPLETED!")


from sklearn.decomposition import PCA

print("\n========== B2: PCA ON RAW DATA ==========")

# Create PCA model
pca_raw = PCA()

# Fit PCA using the original, unscaled features
pca_raw.fit(X)

# Explained variance ratio of the first principal component
print("\nPC1 explained variance ratio:")
print(pca_raw.explained_variance_ratio_[0])

# Explained variance ratios of all components
print("\nExplained variance ratios:")
print(pca_raw.explained_variance_ratio_)

# Get loadings for PC1
pc1_loadings = pd.Series(
    pca_raw.components_[0],
    index=X.columns
)

# Sort loadings by absolute value (largest contribution first)
pc1_sorted = pc1_loadings.reindex(
    pc1_loadings.abs().sort_values(ascending=False).index
)

print("\nPC1 loadings (sorted by absolute value):")
print(pc1_sorted)

# Save loadings
pc1_sorted.to_csv("results/B2_raw_PC1_loadings.csv")

print("\nB2 COMPLETED!")


from sklearn.preprocessing import StandardScaler

print("\n========== B3: STANDARDIZED PCA ==========")

# Step 1: Standardize the features
scaler = StandardScaler(with_mean=True, with_std=True)
Z = scaler.fit_transform(X)

# Check standardized means and standard deviations
print("\nMeans after standardization:")
print(Z.mean(axis=0))

print("\nStandard deviations after standardization:")
print(Z.std(axis=0))

# Step 2: Perform PCA on standardized data
pca = PCA()
pca.fit(Z)

# Explained variance ratios
explained_variance = pca.explained_variance_ratio_

print("\nExplained variance ratios:")
print(explained_variance)

# Cumulative explained variance
cumulative_variance = np.cumsum(explained_variance)

print("\nCumulative explained variance:")
print(cumulative_variance)

# Number of components needed to explain at least 90% variance
n_components_90 = np.argmax(cumulative_variance >= 0.90) + 1

print("\nComponents needed for 90% variance:")
print(n_components_90)

# Variance explained by PC1 and PC2 together
print("\nPC1 + PC2 explained variance:")
print(explained_variance[0] + explained_variance[1])

# Step 3: Scree plot
plt.figure(figsize=(9, 5))

components = np.arange(1, len(explained_variance) + 1)

plt.bar(components, explained_variance, label="Individual variance")
plt.plot(components, cumulative_variance, marker="o",
         color="red", label="Cumulative variance")

plt.axhline(y=0.90, color="green", linestyle="--",
            label="90% variance")

plt.xlabel("Principal component")
plt.ylabel("Explained variance ratio")
plt.title("PCA Scree Plot - Standardized Wine Dataset")
plt.xticks(components)
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("results/B3_scree_plot.png", dpi=300, bbox_inches="tight")
plt.close()

# Step 4: PC1 and PC2 loadings
pc1 = pd.Series(pca.components_[0], index=X.columns)
pc2 = pd.Series(pca.components_[1], index=X.columns)

print("\nPC1 loadings (sorted by absolute value):")
print(pc1.reindex(pc1.abs().sort_values(ascending=False).index))

print("\nPC2 loadings (sorted by absolute value):")
print(pc2.reindex(pc2.abs().sort_values(ascending=False).index))

# Step 5: Scatter plot using PC1 and PC2
X_pca = pca.transform(Z)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.8)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine Dataset - First Two Principal Components")
plt.grid(alpha=0.3)

plt.savefig("results/B3_PCA_scatter.png", dpi=300, bbox_inches="tight")
plt.close()

# Save explained variance information
variance_table = pd.DataFrame({
    "Component": components,
    "Explained variance": explained_variance,
    "Cumulative variance": cumulative_variance
})

variance_table.to_csv("results/B3_explained_variance.csv", index=False)

print("\nB3 COMPLETED!")


from sklearn.cluster import KMeans

print("\n========== B4: K-MEANS CLUSTERING ==========")

# EXPERIMENT 1: k=3, different random initializations

print("\n--- Experiment 1: Different random states ---")

inertias_random = []

for random_state in range(8):
    km = KMeans(
        n_clusters=3,
        n_init=1,
        random_state=random_state
    )

    km.fit(Z)

    inertias_random.append(km.inertia_)

    print(
        f"Random state {random_state}: "
        f"Inertia = {km.inertia_:.4f}"
    )

print("\nMinimum inertia:")
print(min(inertias_random))

print("\nMaximum inertia:")
print(max(inertias_random))

# Save results
random_results = pd.DataFrame({
    "random_state": range(8),
    "inertia": inertias_random
})

random_results.to_csv(
    "results/B4_random_initializations.csv",
    index=False
)


# EXPERIMENT 2: Test k from 1 to 10

print("\n--- Experiment 2: Elbow method ---")

inertias_k = []

for k in range(1, 11):
    km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=0
    )

    km.fit(Z)

    inertias_k.append(km.inertia_)

    print(f"k = {k}: Inertia = {km.inertia_:.4f}")

# Save results
elbow_results = pd.DataFrame({
    "k": range(1, 11),
    "inertia": inertias_k
})

elbow_results.to_csv(
    "results/B4_elbow_results.csv",
    index=False
)

# Elbow plot
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    inertias_k,
    marker="o"
)

plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Method")
plt.xticks(range(1, 11))
plt.grid(alpha=0.3)

plt.savefig(
    "results/B4_elbow_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nB4 COMPLETED!")


print("\n========== B5: ANALYZE CLUSTERS ==========")

# Fit final K-Means model
km_final = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=0
)

labels = km_final.fit_predict(Z)

# Cluster sizes
cluster_sizes = np.bincount(labels)

print("\nCluster sizes:")
for cluster_id, size in enumerate(cluster_sizes):
    print(f"Cluster {cluster_id}: {size} samples")

# Convert cluster centers back to original units
centers_original = scaler.inverse_transform(
    km_final.cluster_centers_
)

centers_df = pd.DataFrame(
    centers_original,
    columns=X.columns
)

print("\nCluster centers in original units:")
print(centers_df.round(3))

# Save cluster centers
centers_df.to_csv(
    "results/B5_cluster_centers.csv",
    index_label="cluster"
)

# Save cluster sizes
sizes_df = pd.DataFrame({
    "cluster": range(3),
    "size": cluster_sizes
})

sizes_df.to_csv(
    "results/B5_cluster_sizes.csv",
    index=False
)

# Plot clusters using first two principal components
plt.figure(figsize=(8, 6))

for cluster_id in range(3):
    mask = labels == cluster_id

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=f"Cluster {cluster_id}",
        alpha=0.8
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("K-Means Clusters in PCA Space")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    "results/B5_clusters_PCA.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nB5 COMPLETED!")


print("\n========== B6: COMPARE WITH CULTIVAR LABELS ==========")

# Reveal cultivar labels for evaluation
print("\nReal cultivar distribution:")
print(cultivar.value_counts().sort_index())


# Helper function to calculate agreement
def evaluate_clustering(data, method_name):

    km = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=0
    )

    cluster_labels = km.fit_predict(data)

    # Compare real cultivars with predicted clusters
    table = pd.crosstab(
        cultivar,
        cluster_labels,
        rownames=["Cultivar"],
        colnames=["Cluster"]
    )

    # Agreement calculation
    agreement = table.max(axis=0).sum() / len(cultivar)

    print(f"\n--- {method_name} ---")
    print("\nContingency table:")
    print(table)

    print(f"\nAgreement: {agreement:.4f}")
    print(f"Agreement (%): {agreement * 100:.2f}%")

    return agreement


# Method 1: Standardized features
agreement_scaled = evaluate_clustering(
    Z,
    "K-Means on standardized features"
)

# Method 2: Raw features
agreement_raw = evaluate_clustering(
    X,
    "K-Means on raw features"
)

# Method 3: First two standardized principal components
agreement_pca2 = evaluate_clustering(
    X_pca[:, :2],
    "K-Means on first two standardized PCs"
)


# Comparison table
agreement_df = pd.DataFrame({
    "Method": [
        "Standardized features",
        "Raw features",
        "First two PCs"
    ],
    "Agreement": [
        agreement_scaled,
        agreement_raw,
        agreement_pca2
    ]
})

print("\n========== AGREEMENT COMPARISON ==========")
print(agreement_df)

# Save results
agreement_df.to_csv(
    "results/B agreement.csv",
    index=False
)

print("\nB6 COMPLETED!")



# ============================================================
# BONUS: SUPERVISED WINE CLASSIFICATION
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

print("\n========== BONUS: SUPERVISED CLASSIFICATION ==========")

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    cultivar,
    test_size=0.25,
    random_state=42,
    stratify=cultivar
)

# Model 1: KNN using all 13 features
knn_full = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

knn_full.fit(X_train, y_train)
pred_full = knn_full.predict(X_test)

acc_full = accuracy_score(y_test, pred_full)

# Model 2: KNN using only 2 PCA components
knn_pca = make_pipeline(
    StandardScaler(),
    PCA(n_components=2),
    KNeighborsClassifier(n_neighbors=5)
)

knn_pca.fit(X_train, y_train)
pred_pca = knn_pca.predict(X_test)

acc_pca = accuracy_score(y_test, pred_pca)

# Display results
print(f"KNN with all 13 features: {acc_full:.4f}")
print(f"KNN with 2 PCA components: {acc_pca:.4f}")

print("\nBonus comparison completed!")