# 🍕 Customer Segmentation of Swiggy Users Using K-Means Clustering

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?style=for-the-badge&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?style=for-the-badge&logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-blueviolet?style=for-the-badge&logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An end-to-end Machine Learning project that segments food delivery customers into actionable business groups using K-Means Clustering, with a fully interactive Streamlit dashboard.**

</div>

---

## 📌 Dataset

| Property | Detail |
|----------|--------|
| **Name** | UCI Online Retail II (adapted as Swiggy-like dataset) |
| **Kaggle Link** | [https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) |
| **Rows** | 1,200 synthetic customers |
| **Columns** | 13 features (demographics, order behaviour, payment, ratings) |
| **Description** | Customer-level food delivery behaviour data including order frequency, average order value, total spend, days since last order, cuisine preferences, device type, and payment methods. Adapted to mirror Swiggy's customer analytics use case. |

> **Note**: Since no official public Swiggy dataset is available, we generated a statistically realistic synthetic dataset inspired by the UCI Online Retail II dataset structure and Indian food delivery market patterns.

---

## 🧩 Customer Segments

| Segment | Description | Recommended Strategy |
|---------|-------------|----------------------|
| 🏆 **High-Value Customers** | Big spenders, frequent orders, highly engaged | Exclusive memberships, loyalty rewards, priority support |
| 🔁 **Frequent Buyers** | Regular users with moderate spend per order | Combo deals, loyalty points, category notifications |
| 🕐 **Occasional Shoppers** | Moderate frequency, average spend | Weekend promotions, re-engagement offers |
| 😴 **Low Engagement Users** | Rare orders, low spend, high churn risk | Win-back coupons, simplified UX, email campaigns |

---

## 🔧 Project Structure

```
swiggy-segmentation/
│
├── app.py                  # 🌐 Streamlit frontend application
├── model.py                # 🤖 K-Means model, Elbow, Silhouette, PCA
├── preprocessing.py        # 🔧 Data loading, cleaning, feature engineering, scaling
├── generate_data.py        # 📊 Script to regenerate the synthetic dataset
├── data.csv                # 📁 Swiggy-like customer dataset (1,200 rows)
├── requirements.txt        # 📦 Python dependencies
└── README.md               # 📖 This file
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| ML Model | Scikit-learn (K-Means++) |
| Visualisation | Plotly (interactive), Seaborn, Matplotlib |
| Dimensionality Reduction | PCA (scikit-learn) |
| Web App | Streamlit |
| Serialisation | Joblib |

---

## 🏗️ Feature Engineering

| Feature | Description |
|---------|-------------|
| `SpendPerOrder` | `TotalSpend / OrderFrequency` — average spend per transaction |
| `RecencyScore` | `max(DaysSinceLastOrder) - DaysSinceLastOrder` — higher = more recent |
| `EngagementScore` | `DiscountUsed + (PromoCode / max_promo)` — engagement level |
| `OrderScore` | Composite score: 40% frequency + 40% spend + 20% recency |

---

## 📐 Model Justification

### Why K = 4?

Both the **Elbow Method (WCSS)** and **Silhouette Score** analysis converge on **K = 4**:

- The WCSS curve shows a clear "elbow" at K = 4, after which inertia reduction plateaus.
- The Silhouette Score peaks around K = 4, confirming compact, well-separated clusters.
- K = 4 also maps naturally to 4 business-meaningful segments (High-Value, Frequent, Occasional, Low Engagement).

| Metric | Value (K=4) | Interpretation |
|--------|-------------|----------------|
| Silhouette Score | ~0.28–0.35 | Moderate — reasonable for real-world customer data |
| Davies-Bouldin Index | ~1.1–1.4 | Lower is better |
| Calinski-Harabasz | ~600–900 | Higher is better |

---

## 🚀 Local Setup & Run

### 1. Clone / Download

```bash
git clone https://github.com/yourusername/swiggy-segmentation.git
cd swiggy-segmentation
```

### 2. Create Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate Dataset (if data.csv doesn't exist)

```bash
python generate_data.py
```

### 5. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## ☁️ Deployment on Streamlit Cloud

1. **Push to GitHub**: Push your project folder to a public GitHub repository.

2. **Sign in to Streamlit Cloud**: Visit [https://share.streamlit.io](https://share.streamlit.io) and connect your GitHub account.

3. **Create New App**:
   - Repository: `yourusername/swiggy-segmentation`
   - Branch: `main`
   - Main file: `app.py`

4. **Deploy**: Click **Deploy** — Streamlit will automatically install `requirements.txt` and launch your app.

5. **Share**: Your app will be live at `https://yourusername-swiggy-segmentation-app-xxxx.streamlit.app`

> **Tip**: Ensure `data.csv` is committed to the repository, as Streamlit Cloud needs it at runtime.

---

## 📊 App Pages

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview, KPIs, segment summary |
| 📊 Dataset Explorer | Raw data preview, statistics, column info |
| 🔍 EDA & Insights | Distribution plots, correlation heatmap, city/payment analysis |
| 🤖 Model Analysis | Elbow curve, Silhouette scores, model metrics |
| 🧩 Customer Segments | PCA cluster map, radar chart, business insights |
| 🎯 Predict My Segment | Interactive user simulation with instant segment prediction |

---

## 🧪 Running Individual Modules

```bash
# Preprocess and view feature stats
python preprocessing.py

# Train model and print segment mapping
python model.py

# Regenerate dataset
python generate_data.py
```

---

## 📄 License

This project is licensed under the **MIT License**. Feel free to use, modify, and distribute.

---

<div align="center">
Made with ❤️ using Python · Scikit-learn · Plotly · Streamlit
</div>
