"""
Script to generate a realistic synthetic Swiggy-like customer dataset.
Run this once to produce data.csv.
"""

import numpy as np
import pandas as pd
import random

np.random.seed(42)
random.seed(42)

n = 1200

cities = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune", "Kolkata", "Ahmedabad"]
cuisines = ["North Indian", "South Indian", "Chinese", "Biryani", "Pizza", "Burger", "Healthy", "Desserts"]
devices = ["Android", "iOS", "Web"]
payments = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Wallet"]

# Segment 1: High-Value (300 users)
hv_orders = np.random.randint(18, 35, 300)
hv_avg = np.random.uniform(400, 900, 300)
hv_spend = hv_orders * hv_avg * np.random.uniform(0.9, 1.1, 300)
hv_last = np.random.randint(1, 10, 300)
hv_age = np.random.randint(25, 45, 300)

# Segment 2: Frequent Buyers (400 users)
fb_orders = np.random.randint(10, 20, 400)
fb_avg = np.random.uniform(180, 450, 400)
fb_spend = fb_orders * fb_avg * np.random.uniform(0.9, 1.1, 400)
fb_last = np.random.randint(5, 20, 400)
fb_age = np.random.randint(20, 38, 400)

# Segment 3: Low Engagement (300 users)
le_orders = np.random.randint(1, 8, 300)
le_avg = np.random.uniform(80, 220, 300)
le_spend = le_orders * le_avg * np.random.uniform(0.9, 1.1, 300)
le_last = np.random.randint(20, 90, 300)
le_age = np.random.randint(18, 60, 300)

# Segment 4: Occasional (200 users)
oc_orders = np.random.randint(4, 12, 200)
oc_avg = np.random.uniform(120, 350, 200)
oc_spend = oc_orders * oc_avg * np.random.uniform(0.9, 1.1, 200)
oc_last = np.random.randint(10, 45, 200)
oc_age = np.random.randint(22, 55, 200)

all_orders = np.concatenate([hv_orders, fb_orders, le_orders, oc_orders])
all_avg    = np.concatenate([hv_avg,    fb_avg,    le_avg,    oc_avg])
all_spend  = np.concatenate([hv_spend,  fb_spend,  le_spend,  oc_spend])
all_last   = np.concatenate([hv_last,   fb_last,   le_last,   oc_last])
all_age    = np.concatenate([hv_age,    fb_age,    le_age,    oc_age])

df = pd.DataFrame({
    "CustomerID":         [f"SWGY{str(i).zfill(5)}" for i in range(1, n + 1)],
    "Age":                all_age,
    "City":               [random.choice(cities) for _ in range(n)],
    "OrderFrequency":     all_orders,
    "AvgOrderValue":      np.round(all_avg, 2),
    "TotalSpend":         np.round(all_spend, 2),
    "DaysSinceLastOrder": all_last,
    "CuisinePreference":  [random.choice(cuisines) for _ in range(n)],
    "DeviceType":         [random.choice(devices) for _ in range(n)],
    "PaymentMethod":      [random.choice(payments) for _ in range(n)],
    "RatingGiven":        np.round(np.clip(np.random.normal(3.8, 0.6, n), 1.0, 5.0), 1),
    "DiscountUsed":       np.random.randint(0, 2, n),          # 0 or 1
    "PromoCode":          np.random.randint(0, 15, n),         # times used
})

# Inject ~3% missing values naturally
for col in ["RatingGiven", "CuisinePreference", "PaymentMethod"]:
    mask = np.random.choice([True, False], size=n, p=[0.03, 0.97])
    df.loc[mask, col] = np.nan

df.to_csv("data.csv", index=False)
print(f"✅ data.csv generated with {len(df)} rows and {len(df.columns)} columns.")
print(df.head())
