"""
app.py
======
Streamlit app for Swiggy Customer Segmentation using K-Means Clustering.

Pages (sidebar navigation):
  1. 🏠 Home
  2. 📊 Dataset Explorer
  3. 🔍 EDA & Insights
  4. 🤖 Model Analysis
  5. 🧩 Customer Segments
  6. 🎯 Predict My Segment
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ─── Page config (MUST be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Swiggy Customer Segmentation",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Import project modules ───────────────────────────────────────────────────
from preprocessing import run_preprocessing_pipeline, FEATURE_COLS
from model import (
    compute_elbow, plot_elbow,
    compute_silhouette_scores, plot_silhouette_scores,
    train_kmeans, assign_segments,
    pca_reduce, plot_clusters_2d,
    plot_segment_distribution, plot_feature_by_segment,
    plot_radar_chart, predict_segment,
    OPTIMAL_K, SEGMENT_NAMES, SEGMENT_COLORS,
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #0f1929 50%, #0d0d1a 100%);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #0f1929 100%);
    border-right: 1px solid rgba(255,107,53,0.2);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(255,107,53,0.12) 0%, rgba(78,205,196,0.08) 100%);
    border: 1px solid rgba(255,107,53,0.3);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(255,107,53,0.25);
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #FF6B35, #4ECDC4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label {
    font-size: 0.85rem;
    color: #94a3b8;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Section headers */
.section-header {
    background: linear-gradient(90deg, #FF6B35 0%, #4ECDC4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 1.8rem;
    font-weight: 800;
    margin-bottom: 1rem;
}

/* Segment cards */
.segment-card {
    background: rgba(20, 25, 40, 0.9);
    border-radius: 16px;
    padding: 20px;
    border-left: 4px solid;
    margin-bottom: 12px;
    backdrop-filter: blur(10px);
}

/* Predict button */
.stButton > button {
    background: linear-gradient(90deg, #FF6B35, #e05a28) !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 0.6rem 2rem !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(255,107,53,0.4) !important;
}

/* DataFrames */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* Divider */
hr { border-color: rgba(255,107,53,0.2); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED DATA LOADING & MODELLING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="⚡ Loading & preprocessing data...")
def get_pipeline_data():
    df, X_scaled, scaler, feature_df = run_preprocessing_pipeline("data.csv")
    return df, X_scaled, scaler, feature_df


@st.cache_data(show_spinner="🤖 Training K-Means model...")
def get_model_results(_X_scaled):
    km = train_kmeans(_X_scaled)
    labels = km.labels_
    return km, labels


@st.cache_data(show_spinner="🧩 Computing PCA...")
def get_pca(_X_scaled):
    return pca_reduce(_X_scaled)


@st.cache_data(show_spinner="📐 Computing Elbow & Silhouette...")
def get_eval_data(_X_scaled):
    elbow_data = compute_elbow(_X_scaled)
    sil_data   = compute_silhouette_scores(_X_scaled)
    return elbow_data, sil_data


# ─────────────────────────────────────────────────────────────────────────────
# LOAD EVERYTHING
# ─────────────────────────────────────────────────────────────────────────────
df_raw, X_scaled, scaler, feature_df = get_pipeline_data()
km_model, labels = get_model_results(X_scaled)
df_seg, name_map = assign_segments(df_raw, labels)
X_pca = get_pca(X_scaled)
elbow_data, sil_data = get_eval_data(X_scaled)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px;'>
        <div style='font-size:3rem;'>🍕</div>
        <div style='font-size:1.2rem; font-weight:800; background: linear-gradient(90deg,#FF6B35,#4ECDC4);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            Swiggy Segmentation
        </div>
        <div style='font-size:0.75rem; color:#64748b; margin-top:4px;'>
            K-Means Customer Analytics
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠 Home",
            "📊 Dataset Explorer",
            "🔍 EDA & Insights",
            "🤖 Model Analysis",
            "🧩 Customer Segments",
            "🎯 Predict My Segment",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    # Quick stats in sidebar
    st.markdown("**📌 Quick Stats**")
    st.metric("Total Customers", f"{len(df_seg):,}")
    st.metric("K (Clusters)", OPTIMAL_K)
    from sklearn.metrics import silhouette_score
    sil_val = silhouette_score(X_scaled, labels)
    st.metric("Silhouette Score", f"{sil_val:.4f}")

    st.divider()
    st.caption("Dataset: Synthetic Swiggy-like\nAdapted from UCI Online Retail")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1: HOME
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div style='text-align:center; padding: 40px 0 24px;'>
        <div style='font-size:4rem; margin-bottom:10px;'>🍕</div>
        <h1 style='font-size:2.8rem; font-weight:900;
            background: linear-gradient(90deg, #FF6B35 0%, #4ECDC4 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin-bottom: 8px;'>
            Swiggy Customer Segmentation
        </h1>
        <p style='color:#94a3b8; font-size:1.15rem; max-width:700px; margin:0 auto;'>
            Uncovering hidden customer groups using <strong style="color:#FF6B35;">K-Means Clustering</strong>
            to drive personalised marketing & retention strategies.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    kpis = [
        ("👥", f"{len(df_seg):,}", "Total Customers"),
        ("💰", f"₹{df_seg['TotalSpend'].mean():,.0f}", "Avg Total Spend"),
        ("🛒", f"{df_seg['OrderFrequency'].mean():.1f}", "Avg Orders"),
        ("⭐", f"{df_seg['RatingGiven'].mean():.2f}", "Avg Rating"),
    ]
    for col, (icon, val, label) in zip([col1, col2, col3, col4], kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style='font-size:1.8rem;'>{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # About section
    col_a, col_b = st.columns([1.6, 1])
    with col_a:
        st.markdown("### 📌 About This Project")
        st.markdown("""
        This project applies **unsupervised machine learning** to segment Swiggy-like food delivery customers
        into distinct behavioral groups. The pipeline includes:

        | Step | Description |
        |------|-------------|
        | 🗂️ Data | 1,200-row synthetic Swiggy customer dataset |
        | 🔧 Preprocessing | Missing value imputation, encoding, StandardScaler |
        | 🏗️ Feature Engineering | SpendPerOrder, RecencyScore, EngagementScore, OrderScore |
        | 📐 Model Selection | Elbow Method + Silhouette Score → **K = 4** |
        | 🤖 Clustering | K-Means++ with 20 initialisations |
        | 🧩 Segments | 4 business-friendly customer types |
        | 🎯 App | Interactive Streamlit dashboard with prediction |

        ---
        **Dataset**: Adapted from UCI Online Retail II (Kaggle)  
        **Kaggle Link**: [https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
        """)

    with col_b:
        st.markdown("### 🧩 Customer Segments")
        segment_info = {
            "🏆 High-Value Customers":  ("#FF6B35", "Big spenders, frequent orders, highly engaged."),
            "🔁 Frequent Buyers":        ("#4ECDC4", "Regular users with moderate spend per order."),
            "🕐 Occasional Shoppers":   ("#A29BFE", "Moderate frequency, average spend."),
            "😴 Low Engagement Users":   ("#95A5A6", "Rare orders, low spend, high churn risk."),
        }
        for seg, (color, desc) in segment_info.items():
            st.markdown(f"""
            <div class="segment-card" style="border-left-color:{color};">
                <div style='font-weight:700; color:{color};'>{seg}</div>
                <div style='font-size:0.82rem; color:#94a3b8; margin-top:4px;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2: DATASET EXPLORER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dataset Explorer":
    st.markdown('<div class="section-header">📊 Dataset Explorer</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📋 Data Preview", "📈 Statistics", "🔎 Column Info"])

    with tab1:
        n_rows = st.slider("Rows to display", 5, 100, 20)
        st.dataframe(df_raw.head(n_rows), use_container_width=True)
        st.caption(f"Dataset shape: **{df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns**")

    with tab2:
        st.markdown("#### 📊 Descriptive Statistics")
        st.dataframe(df_raw.describe().T.round(2), use_container_width=True)

    with tab3:
        st.markdown("#### 🔎 Column Info")
        info_df = pd.DataFrame({
            "Column": df_raw.columns,
            "Dtype": df_raw.dtypes.values,
            "Non-Null": df_raw.notnull().sum().values,
            "Null %": (df_raw.isnull().sum() / len(df_raw) * 100).round(2).values,
            "Unique Values": df_raw.nunique().values,
        })
        st.dataframe(info_df, use_container_width=True)

    st.divider()
    st.markdown("### 🗂️ Dataset About")
    st.info("""
    **Dataset**: Synthetic Swiggy-like Customer Behaviour Dataset (1,200 rows)  
    **Adapted from**: UCI Online Retail II — [Kaggle Link](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)  
    **Features**: Customer demographics, order behaviour, payment preferences, ratings, and discount usage.  
    **Target**: No supervised target — unsupervised clustering applied.
    """)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3: EDA & INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔍 EDA & Insights":
    st.markdown('<div class="section-header">🔍 EDA & Insights</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Distributions", "🌡️ Correlation", "🏙️ City Analysis", "💳 Payment & Device"
    ])

    with tab1:
        st.markdown("#### Distribution of Key Metrics")
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                df_raw, x="TotalSpend", nbins=40,
                title="💰 Total Spend Distribution",
                color_discrete_sequence=["#FF6B35"],
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.histogram(
                df_raw, x="OrderFrequency", nbins=30,
                title="🛒 Order Frequency Distribution",
                color_discrete_sequence=["#4ECDC4"],
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig = px.histogram(
                df_raw, x="AvgOrderValue", nbins=35,
                title="🧾 Avg Order Value Distribution",
                color_discrete_sequence=["#A29BFE"],
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            fig = px.histogram(
                df_raw, x="DaysSinceLastOrder", nbins=30,
                title="📅 Days Since Last Order",
                color_discrete_sequence=["#FD79A8"],
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("#### 🌡️ Correlation Heatmap")
        numeric_df = df_raw.select_dtypes(include=np.number)
        corr = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(11, 8))
        fig.patch.set_facecolor("#0d0d1a")
        ax.set_facecolor("#0d0d1a")
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, linecolor="#1a1a2e",
            ax=ax, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 9, "color": "white"},
        )
        ax.tick_params(colors="white")
        plt.title("Feature Correlation Matrix", color="white", fontsize=13, pad=12)
        plt.xticks(rotation=45, ha="right", color="white")
        plt.yticks(color="white")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.markdown("#### 🏙️ Spend by City")
        city_df = df_raw.groupby("City")[["TotalSpend", "OrderFrequency"]].mean().reset_index()
        fig = px.bar(
            city_df.sort_values("TotalSpend", ascending=False),
            x="City", y="TotalSpend",
            color="OrderFrequency",
            color_continuous_scale="Viridis",
            title="Average Total Spend by City",
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"))
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.pie(
            df_raw, names="City",
            title="Customer Distribution by City",
            color_discrete_sequence=px.colors.sequential.Plasma_r,
            hole=0.4,
        )
        fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="white"))
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            pm_df = df_raw["PaymentMethod"].value_counts().reset_index()
            pm_df.columns = ["Payment", "Count"]
            fig = px.bar(
                pm_df, x="Payment", y="Count",
                title="💳 Payment Method Usage",
                color="Count", color_continuous_scale="Oranges",
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            dev_df = df_raw["DeviceType"].value_counts().reset_index()
            dev_df.columns = ["Device", "Count"]
            fig2 = px.pie(
                dev_df, names="Device", values="Count",
                title="📱 Device Type Distribution",
                color_discrete_sequence=["#FF6B35", "#4ECDC4", "#A29BFE"],
                hole=0.45,
            )
            fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="white"))
            st.plotly_chart(fig2, use_container_width=True)

        # Cuisine preference
        cuis_df = df_raw["CuisinePreference"].value_counts().reset_index()
        cuis_df.columns = ["Cuisine", "Count"]
        fig3 = px.bar(
            cuis_df.sort_values("Count", ascending=True),
            x="Count", y="Cuisine", orientation="h",
            title="🍽️ Popular Cuisine Preferences",
            color="Count", color_continuous_scale="teal",
        )
        fig3.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"), height=380)
        st.plotly_chart(fig3, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4: MODEL ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Analysis":
    st.markdown('<div class="section-header">🤖 Model Analysis</div>', unsafe_allow_html=True)

    st.markdown("""
    ### Why K = 4?
    We evaluated K-Means for K = 2 to 10 using two complementary metrics:
    - **Elbow Method** (WCSS) — identifies the "kink" where adding more clusters gives diminishing returns.
    - **Silhouette Score** — measures how well each point fits its cluster vs. others (higher = better, max 1.0).

    Both methods converge on **K = 4** as the optimal number of clusters.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_elbow(elbow_data), use_container_width=True)
    with col2:
        st.plotly_chart(plot_silhouette_scores(sil_data), use_container_width=True)

    st.divider()

    col_a, col_b, col_c = st.columns(3)
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    sil = silhouette_score(X_scaled, labels)
    db  = davies_bouldin_score(X_scaled, labels)
    ch  = calinski_harabasz_score(X_scaled, labels)

    for col, (icon, val, lbl) in zip(
        [col_a, col_b, col_c],
        [("🧭", f"{sil:.4f}", "Silhouette Score"),
         ("📉", f"{db:.4f}", "Davies-Bouldin Index ↓"),
         ("📈", f"{ch:.1f}", "Calinski-Harabasz ↑")]
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style='font-size:1.8rem;'>{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🏗️ Feature Importance (Std Dev within clusters)")
    feat_std = pd.DataFrame(X_scaled, columns=FEATURE_COLS).std().reset_index()
    feat_std.columns = ["Feature", "Std Dev"]
    fig = px.bar(
        feat_std.sort_values("Std Dev"), x="Std Dev", y="Feature",
        orientation="h", color="Std Dev", color_continuous_scale="Oranges",
        title="Feature Variance (higher = more discriminative)",
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(20,20,30,0.8)", font=dict(color="white"), height=380)
    st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5: CUSTOMER SEGMENTS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🧩 Customer Segments":
    st.markdown('<div class="section-header">🧩 Customer Segments</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🗺️ Cluster Map", "📊 Segment Profiles", "💡 Business Insights"])

    with tab1:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(plot_clusters_2d(df_seg, X_pca), use_container_width=True)
        with col2:
            st.plotly_chart(plot_segment_distribution(df_seg), use_container_width=True)

    with tab2:
        # Summary stats per segment
        st.markdown("#### 📋 Mean Feature Values by Segment")
        profile_cols = ["OrderFrequency", "AvgOrderValue", "TotalSpend", "DaysSinceLastOrder", "RatingGiven", "PromoCode"]
        profile_df = df_seg.groupby("Segment")[profile_cols].mean().round(2)
        st.dataframe(profile_df, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                plot_feature_by_segment(df_seg, "TotalSpend", "💰 Total Spend by Segment"),
                use_container_width=True
            )
        with col2:
            st.plotly_chart(
                plot_feature_by_segment(df_seg, "OrderFrequency", "🛒 Order Frequency by Segment"),
                use_container_width=True
            )

        st.plotly_chart(plot_radar_chart(df_seg), use_container_width=True)

    with tab3:
        st.markdown("### 💡 Business Insights & Recommendations")
        insights = {
            "🏆 High-Value Customers": {
                "color": "#FF6B35",
                "count": len(df_seg[df_seg["Segment"] == "🏆 High-Value Customers"]),
                "insight": "Top revenue drivers. Provide exclusive Swiggy One memberships, priority delivery, and personalised loyalty rewards.",
                "actions": ["🎁 Offer premium subscription discounts", "🚀 Priority customer support", "🍽️ Early access to new restaurants"],
            },
            "🔁 Frequent Buyers": {
                "color": "#4ECDC4",
                "count": len(df_seg[df_seg["Segment"] == "🔁 Frequent Buyers"]),
                "insight": "High-frequency users who are price-conscious. Upsell with combo deals and category-specific offers.",
                "actions": ["💰 Combo & bundle deals", "🎯 Category-based push notifications", "⭐ Loyalty points program"],
            },
            "🕐 Occasional Shoppers": {
                "color": "#A29BFE",
                "count": len(df_seg[df_seg["Segment"] == "🕐 Occasional Shoppers"]),
                "insight": "Have potential but are not habitual. Re-engage with weekend promotions and cuisine-specific offers.",
                "actions": ["📅 Weekend meal deals", "🔔 Personalised re-engagement notifications", "🎟️ First-order-of-week discounts"],
            },
            "😴 Low Engagement Users": {
                "color": "#95A5A6",
                "count": len(df_seg[df_seg["Segment"] == "😴 Low Engagement Users"]),
                "insight": "Churn risk. Requires win-back campaigns with heavy discounts and simplified ordering experience.",
                "actions": ["💸 50% off win-back coupons", "📱 Simplified app UX nudges", "🔄 'We miss you' email campaigns"],
            },
        }

        for seg, info in insights.items():
            count = info["count"]
            pct = count / len(df_seg) * 100
            with st.expander(f"{seg}  —  {count:,} customers ({pct:.1f}%)", expanded=True):
                st.markdown(f"""
                <div style='border-left: 3px solid {info["color"]}; padding-left: 12px; margin-bottom: 10px;'>
                    <p style='color:#e2e8f0;'>{info["insight"]}</p>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("**Recommended Actions:**")
                for action in info["actions"]:
                    st.markdown(f"- {action}")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 6: PREDICT MY SEGMENT
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Predict My Segment":
    st.markdown('<div class="section-header">🎯 Predict My Segment</div>', unsafe_allow_html=True)
    st.markdown("*Simulate a customer profile and instantly discover which segment they belong to.*")

    st.divider()

    col_input, col_result = st.columns([1, 1])

    with col_input:
        st.markdown("#### 👤 Customer Profile Inputs")

        order_freq = st.slider("🛒 Order Frequency (orders/month)", 1, 35, 12)
        avg_order  = st.slider("🧾 Avg Order Value (₹)", 80, 1000, 300)
        total_spend = st.slider("💰 Total Spend (₹)", 100, 30000, 5000)
        days_last   = st.slider("📅 Days Since Last Order", 1, 90, 15)
        rating      = st.slider("⭐ Rating Given", 1.0, 5.0, 3.8, 0.1)
        discount    = st.selectbox("🏷️ Uses Discounts?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        promo       = st.slider("🎟️ Promo Codes Used", 0, 14, 3)

        # Derived features (must match preprocessing)
        spend_per_order  = total_spend / order_freq if order_freq > 0 else 0
        recency_score    = 90 - days_last          # approximate max_days as 90
        engagement_score = discount + (promo / 14)
        order_score      = (
            0.4 * (order_freq / 35) +
            0.4 * (total_spend / 30000) +
            0.2 * (recency_score / 89)
        )

        user_features = {
            "OrderFrequency":     order_freq,
            "AvgOrderValue":      avg_order,
            "TotalSpend":         total_spend,
            "DaysSinceLastOrder": days_last,
            "RatingGiven":        rating,
            "DiscountUsed":       discount,
            "PromoCode":          promo,
            "SpendPerOrder":      spend_per_order,
            "RecencyScore":       recency_score,
            "EngagementScore":    engagement_score,
            "OrderScore":         order_score,
        }

        predict_btn = st.button("🔮 Predict My Segment", use_container_width=True)

    with col_result:
        st.markdown("#### 🧩 Prediction Result")
        if predict_btn:
            predicted_seg = predict_segment(user_features, scaler, km_model, name_map)
            seg_color = SEGMENT_COLORS.get(predicted_seg, "#FF6B35")

            st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, rgba(255,107,53,0.15), rgba(78,205,196,0.1));
                border: 2px solid {seg_color};
                border-radius: 20px;
                padding: 30px;
                text-align: center;
                margin-bottom: 20px;
            '>
                <div style='font-size:4rem; margin-bottom:12px;'>🎯</div>
                <div style='font-size:0.9rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:8px;'>
                    Predicted Segment
                </div>
                <div style='font-size:2rem; font-weight:900; color:{seg_color}; margin-bottom:10px;'>
                    {predicted_seg}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Insights for predicted segment
            insights_map = {
                "🏆 High-Value Customers":  "You're a top-tier Swiggy power user! Expect exclusive deals, premium support, and early access to new features.",
                "🔁 Frequent Buyers":        "You order regularly and love the convenience. You'd benefit most from combo deals and a loyalty points program.",
                "🕐 Occasional Shoppers":   "You order occasionally but have room to grow. Weekend promotions and re-engagement offers are tailored for you.",
                "😴 Low Engagement Users":   "We'd love to see you order more often! A special win-back discount awaits you.",
            }
            msg = insights_map.get(predicted_seg, "Welcome to Swiggy! We have great deals waiting for you.")

            st.info(f"**📢 Insight**: {msg}")

            # Show how input compares to segment mean
            seg_mean = df_seg[df_seg["Segment"] == predicted_seg][["OrderFrequency", "AvgOrderValue", "TotalSpend"]].mean()
            comparison = pd.DataFrame({
                "Metric": ["Order Frequency", "Avg Order Value (₹)", "Total Spend (₹)"],
                "Your Input": [order_freq, avg_order, total_spend],
                "Segment Mean": [seg_mean["OrderFrequency"], seg_mean["AvgOrderValue"], seg_mean["TotalSpend"]],
            })
            st.markdown("**📊 Your Profile vs. Segment Average**")
            st.dataframe(comparison.set_index("Metric").round(0), use_container_width=True)
        else:
            st.markdown("""
            <div style='
                background: rgba(20,25,40,0.7);
                border: 1px dashed rgba(255,107,53,0.3);
                border-radius: 16px;
                padding: 40px;
                text-align: center;
                color: #64748b;
            '>
                <div style='font-size:3rem; margin-bottom:12px;'>🎯</div>
                <div>Adjust the sliders on the left and click<br>
                <strong style='color:#FF6B35;'>Predict My Segment</strong> to see your result.</div>
            </div>
            """, unsafe_allow_html=True)
