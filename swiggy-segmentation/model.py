"""
model.py
========
K-Means Clustering model for Swiggy Customer Segmentation.

Responsibilities:
  - Elbow Method (WCSS) to find optimal K
  - Silhouette Score validation
  - Model training & saving
  - PCA dimensionality reduction for 2D visualisation
  - Business-friendly cluster naming
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
import joblib
import warnings

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
OPTIMAL_K = 4          # Justified by Elbow + Silhouette analysis
RANDOM_STATE = 42

# Business-friendly segment names (keyed by cluster label 0-3)
SEGMENT_NAMES = {
    0: "🏆 High-Value Customers",
    1: "🔁 Frequent Buyers",
    2: "😴 Low Engagement Users",
    3: "🕐 Occasional Shoppers",
}

SEGMENT_COLORS = {
    "🏆 High-Value Customers":   "#FF6B35",
    "🔁 Frequent Buyers":         "#4ECDC4",
    "😴 Low Engagement Users":    "#95A5A6",
    "🕐 Occasional Shoppers":     "#A29BFE",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. ELBOW METHOD
# ─────────────────────────────────────────────────────────────────────────────
def compute_elbow(X_scaled: np.ndarray, k_range: range = range(2, 11)) -> dict:
    """
    Compute Within-Cluster Sum of Squares (WCSS) for a range of K values.
    Returns dict with keys 'k_values' and 'wcss'.
    """
    wcss = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        km.fit(X_scaled)
        wcss.append(km.inertia_)
    return {"k_values": list(k_range), "wcss": wcss}


def plot_elbow(elbow_data: dict) -> go.Figure:
    """Return an interactive Plotly elbow curve."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=elbow_data["k_values"],
        y=elbow_data["wcss"],
        mode="lines+markers",
        line=dict(color="#FF6B35", width=3),
        marker=dict(size=9, color="#FF6B35", line=dict(color="white", width=2)),
        name="WCSS",
    ))
    fig.add_vline(
        x=OPTIMAL_K, line_dash="dash", line_color="#4ECDC4",
        annotation_text=f"Optimal K = {OPTIMAL_K}",
        annotation_font_color="#4ECDC4",
    )
    fig.update_layout(
        title="📐 Elbow Method — Optimal Number of Clusters",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="WCSS (Inertia)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,20,30,0.8)",
        font=dict(color="white"),
        height=400,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. SILHOUETTE SCORE
# ─────────────────────────────────────────────────────────────────────────────
def compute_silhouette_scores(X_scaled: np.ndarray, k_range: range = range(2, 11)) -> dict:
    """Compute average silhouette score for each K."""
    scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        scores.append(round(score, 4))
    return {"k_values": list(k_range), "scores": scores}


def plot_silhouette_scores(sil_data: dict) -> go.Figure:
    """Interactive Plotly bar chart of silhouette scores."""
    colors = [
        "#FF6B35" if k == OPTIMAL_K else "#4ECDC4"
        for k in sil_data["k_values"]
    ]
    fig = go.Figure(go.Bar(
        x=sil_data["k_values"],
        y=sil_data["scores"],
        marker_color=colors,
        text=[f"{s:.3f}" for s in sil_data["scores"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="📊 Silhouette Scores per K",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Silhouette Score",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,20,30,0.8)",
        font=dict(color="white"),
        height=400,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────
def train_kmeans(X_scaled: np.ndarray, k: int = OPTIMAL_K) -> KMeans:
    """Train K-Means with k-means++ initialisation."""
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=500,
        random_state=RANDOM_STATE,
    )
    km.fit(X_scaled)
    joblib.dump(km, "kmeans_model.pkl")
    return km


def load_model() -> KMeans:
    return joblib.load("kmeans_model.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# 4. ASSIGN SEGMENTS
# ─────────────────────────────────────────────────────────────────────────────
def assign_segments(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Assign K-Means cluster labels to the DataFrame and remap to
    business-friendly segment names based on cluster centroids.

    Strategy: rank clusters by mean TotalSpend + OrderFrequency
    to assign meaningful names automatically.
    """
    df = df.copy()
    df["Cluster"] = labels

    # Compute mean TotalSpend and OrderFrequency per cluster
    cluster_stats = df.groupby("Cluster")[["TotalSpend", "OrderFrequency", "DaysSinceLastOrder"]].mean()

    # Rank clusters to assign names
    cluster_stats["SpendRank"] = cluster_stats["TotalSpend"].rank(ascending=False)
    cluster_stats["FreqRank"]  = cluster_stats["OrderFrequency"].rank(ascending=False)
    cluster_stats["RecRank"]   = cluster_stats["DaysSinceLastOrder"].rank(ascending=True)  # lower days = more recent

    # Combined rank (lower = better)
    cluster_stats["CompositeRank"] = cluster_stats["SpendRank"] * 0.5 + cluster_stats["FreqRank"] * 0.3 + cluster_stats["RecRank"] * 0.2
    sorted_clusters = cluster_stats["CompositeRank"].sort_values().index.tolist()

    name_map = {
        sorted_clusters[0]: "🏆 High-Value Customers",
        sorted_clusters[1]: "🔁 Frequent Buyers",
        sorted_clusters[2]: "🕐 Occasional Shoppers",
        sorted_clusters[3]: "😴 Low Engagement Users",
    }

    df["Segment"] = df["Cluster"].map(name_map)
    return df, name_map


# ─────────────────────────────────────────────────────────────────────────────
# 5. PCA VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
def pca_reduce(X_scaled: np.ndarray) -> np.ndarray:
    """Reduce to 2 principal components for plotting."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    return pca.fit_transform(X_scaled)


def plot_clusters_2d(df: pd.DataFrame, X_pca: np.ndarray) -> go.Figure:
    """Interactive 2D scatter of clusters via PCA."""
    plot_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Segment": df["Segment"],
        "TotalSpend": df["TotalSpend"].round(0),
        "OrderFrequency": df["OrderFrequency"],
        "CustomerID": df["CustomerID"],
    })

    fig = px.scatter(
        plot_df,
        x="PC1", y="PC2",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        hover_data=["CustomerID", "TotalSpend", "OrderFrequency"],
        title="🧩 Customer Segments — PCA 2D Projection",
        labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2"},
    )
    fig.update_traces(marker=dict(size=7, opacity=0.8))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,20,30,0.8)",
        font=dict(color="white"),
        legend_title="Customer Segment",
        height=500,
    )
    return fig


def plot_segment_distribution(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing segment distribution."""
    seg_counts = df["Segment"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Count"]

    fig = px.pie(
        seg_counts, names="Segment", values="Count",
        title="📊 Segment Distribution",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        hole=0.5,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
    )
    return fig


def plot_feature_by_segment(df: pd.DataFrame, feature: str, title: str) -> go.Figure:
    """Box plot of a feature broken down by segment."""
    fig = px.box(
        df, x="Segment", y=feature,
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        title=title,
        points="outliers",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,20,30,0.8)",
        font=dict(color="white"),
        height=400,
        showlegend=False,
        xaxis_tickangle=-15,
    )
    return fig


def plot_radar_chart(df: pd.DataFrame) -> go.Figure:
    """Radar chart of mean features per segment."""
    features = ["OrderFrequency", "AvgOrderValue", "TotalSpend", "RatingGiven", "PromoCode"]
    segments = df["Segment"].unique()

    fig = go.Figure()
    for seg in segments:
        sub = df[df["Segment"] == seg]
        # Normalize each feature to 0-1
        vals = []
        for f in features:
            mn, mx = df[f].min(), df[f].max()
            v = (sub[f].mean() - mn) / (mx - mn + 1e-9)
            vals.append(round(v, 3))
        vals += [vals[0]]  # Close the radar loop

        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=features + [features[0]],
            fill="toself",
            name=seg,
            line_color=SEGMENT_COLORS.get(seg, "#fff"),
            opacity=0.7,
        ))

    fig.update_layout(
        polar=dict(bgcolor="rgba(20,20,30,0.8)"),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        title="🕸️ Segment Feature Radar",
        height=480,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. PREDICT SINGLE USER SEGMENT
# ─────────────────────────────────────────────────────────────────────────────
def predict_segment(
    user_features: dict,
    scaler,
    km_model: KMeans,
    name_map: dict,
) -> str:
    """
    Predict the segment for a single user from raw feature inputs.

    user_features keys must match FEATURE_COLS in preprocessing.py:
      OrderFrequency, AvgOrderValue, TotalSpend, DaysSinceLastOrder,
      RatingGiven, DiscountUsed, PromoCode,
      SpendPerOrder, RecencyScore, EngagementScore, OrderScore
    """
    from preprocessing import FEATURE_COLS
    vec = np.array([[user_features[c] for c in FEATURE_COLS]])
    vec_scaled = scaler.transform(vec)
    cluster = km_model.predict(vec_scaled)[0]
    return name_map.get(cluster, f"Cluster {cluster}")


if __name__ == "__main__":
    from preprocessing import run_preprocessing_pipeline

    print("🔄 Running preprocessing...")
    df, X_scaled, scaler, feature_df = run_preprocessing_pipeline()

    print("📐 Computing Elbow curve...")
    elbow = compute_elbow(X_scaled)
    print("  WCSS:", elbow["wcss"])

    print("📊 Computing Silhouette scores...")
    sil = compute_silhouette_scores(X_scaled)
    print("  Silhouette:", sil["scores"])

    print(f"🤖 Training K-Means with K={OPTIMAL_K}...")
    km = train_kmeans(X_scaled)
    labels = km.labels_

    df_seg, name_map = assign_segments(df, labels)
    print("\n📌 Cluster → Segment mapping:")
    for k, v in name_map.items():
        print(f"   Cluster {k} → {v}")

    print("\n📊 Segment counts:")
    print(df_seg["Segment"].value_counts())

    sil_final = silhouette_score(X_scaled, labels)
    print(f"\n✅ Final Silhouette Score (K={OPTIMAL_K}): {sil_final:.4f}")
