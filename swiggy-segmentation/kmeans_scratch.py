"""
kmeans_scratch.py
=================
From-scratch K-Means Clustering implementation using make_blobs.
This is the backend algorithm demonstration — not part of the Streamlit UI.

Steps:
  1. Import libraries
  2. Create synthetic dataset with make_blobs
  3. Initialize random centroids
  4. Define Euclidean distance
  5. Assign & Update functions
  6. Predict cluster labels
  7. Run pipeline and plot results

Run standalone:
    python kmeans_scratch.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

# ─── Step 1: Parameters ───────────────────────────────────────────────────────
k = 3

# ─── Step 2: Create synthetic dataset ────────────────────────────────────────
X, y = make_blobs(n_samples=500, n_features=2, centers=3, random_state=23)

fig = plt.figure(0)
plt.grid(True)
plt.scatter(X[:, 0], X[:, 1])
plt.title("Clustering Dataset")
plt.show()

# ─── Step 3: Initialize random centroids ─────────────────────────────────────
clusters = {}
np.random.seed(23)

for idx in range(k):
    center = 2 * (2 * np.random.random((X.shape[1],)) - 1)
    clusters[idx] = {"center": center, "points": []}

# ─── Step 4: Plot initial centroids ──────────────────────────────────────────
plt.scatter(X[:, 0], X[:, 1])
plt.grid(True)
for i in clusters:
    center = clusters[i]["center"]
    plt.scatter(center[0], center[1], marker="*", c="red")
plt.title("Data Points with Random Centroids")
plt.show()

# ─── Step 5: Euclidean distance ───────────────────────────────────────────────
def distance(p1, p2):
    return np.sqrt(np.sum((p1 - p2) ** 2))

# ─── Step 6: Assign and Update functions ──────────────────────────────────────
def assign_clusters(X, clusters):
    for idx in range(X.shape[0]):
        dist = []
        curr_x = X[idx]
        for i in range(k):
            dis = distance(curr_x, clusters[i]["center"])
            dist.append(dis)
        curr_cluster = np.argmin(dist)
        clusters[curr_cluster]["points"].append(curr_x)
    return clusters

def update_clusters(X, clusters):
    for i in range(k):
        points = np.array(clusters[i]["points"])
        if points.shape[0] > 0:
            new_center = points.mean(axis=0)
            clusters[i]["center"] = new_center
            clusters[i]["points"] = []
    return clusters

# ─── Step 7: Predict cluster labels ──────────────────────────────────────────
def pred_cluster(X, clusters):
    pred = []
    for i in range(X.shape[0]):
        dist = []
        for j in range(k):
            dist.append(distance(X[i], clusters[j]["center"]))
        pred.append(np.argmin(dist))
    return pred

# ─── Step 8: Run the pipeline ────────────────────────────────────────────────
clusters = assign_clusters(X, clusters)
clusters = update_clusters(X, clusters)
pred = pred_cluster(X, clusters)

# ─── Step 9: Plot final result ────────────────────────────────────────────────
plt.scatter(X[:, 0], X[:, 1], c=pred)
for i in clusters:
    center = clusters[i]["center"]
    plt.scatter(center[0], center[1], marker="^", c="red")
plt.title("K-Means Clustering Result")
plt.grid(True)
plt.show()
