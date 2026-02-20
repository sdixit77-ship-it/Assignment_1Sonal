# -*- coding: utf-8 -*-
"""
Created on Mon Feb  9 17:29:52 2026

@author: Sonal
"""

#Asian Games#
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

plt.close('all')

# =========================
# 1. LOAD DATA
# =========================
file_path = r"C:\Users\Sonal\Downloads\Assignment_AsianGamesMedals.csv"
df = pd.read_csv(file_path)

print("Dataset loaded successfully")

# =========================
# 2. DATA CLEANING
# =========================
num_cols = ["Year","Gold","Silver","Bronze","Total","Rank"]

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna()
df = df.sort_values("Year")

print(df.head())

# =========================
# 3. OVERALL MEDAL COUNT
# =========================
print("\n===== Overall Medal Count by NOC =====")
medal_by_noc = df.groupby("NOC")[["Gold","Silver","Bronze","Total"]].sum().sort_values("Total", ascending=False)
print(medal_by_noc.head(10))

print("\n===== Total Medals Won by India =====")
india_total = df[df["NOC"]=="India"][["Gold","Silver","Bronze","Total"]].sum()
print(india_total)

# =========================
# 4. YEARLY TRENDS
# =========================
top_nocs = ["China", "Japan", "South Korea", "India"]

# Medal trend of major NOCs
plt.figure(figsize=(8,5))
for noc in top_nocs:
    temp = df[df["NOC"]==noc]
    plt.plot(temp["Year"], temp["Total"], marker='o', label=noc)

plt.title("Medal Trend of Major NOCs")
plt.xlabel("Year")
plt.ylabel("Total Medals")
plt.legend()
plt.grid(True)
plt.show()

# India Gold, Silver, Bronze trend
india = df[df["NOC"]=="India"]

plt.figure(figsize=(8,5))
plt.plot(india["Year"], india["Gold"], marker='o', label="Gold")
plt.plot(india["Year"], india["Silver"], marker='o', label="Silver")
plt.plot(india["Year"], india["Bronze"], marker='o', label="Bronze")

plt.title("India Medal Trend")
plt.xlabel("Year")
plt.ylabel("Medals")
plt.legend()
plt.grid(True)
plt.show()

# Rank trend of major NOCs
plt.figure(figsize=(8,5))
for noc in top_nocs:
    temp = df[df["NOC"]==noc]
    plt.plot(temp["Year"], temp["Rank"], marker='o', label=noc)

plt.gca().invert_yaxis()
plt.title("Rank Trend of Major NOCs")
plt.xlabel("Year")
plt.ylabel("Rank")
plt.legend()
plt.grid(True)
plt.show()

# =========================
# 5. TOP PERFORMERS
# =========================
print("\n===== NOCs in Top 3 Positions =====")
top3 = df[df["Rank"] <= 3]["NOC"].value_counts()
print(top3)

best_year_india = india.loc[india["Total"].idxmax()]
print("\n===== Best Year for India =====")
print(best_year_india)

print("\n===== Top 3 Years of India's Performance =====")
print(india.sort_values("Total", ascending=False).head(3))

rank1 = df[df["Rank"]==1]["NOC"].value_counts()
print("\n===== Times each NOC finished Rank 1 =====")
print(rank1)

india_top3 = df[(df["NOC"]=="India") & (df["Rank"]<=3)]
print("\nTimes India ranked in Top 3:", len(india_top3))

# Rank change
india = india.sort_values("Year")
india["Rank_change"] = india["Rank"].diff()
print("\n===== India Rank Change Year over Year =====")
print(india[["Year","Rank","Rank_change"]])

# =========================
# 6. CORRELATION
# =========================
corr = df[["Rank","Total"]].corr()
print("\n===== Correlation between Rank and Total Medals =====")
print(corr)

plt.figure(figsize=(6,5))
plt.scatter(df["Total"], df["Rank"])
plt.gca().invert_yaxis()
plt.title("Correlation between Rank and Total Medals")
plt.xlabel("Total Medals")
plt.ylabel("Rank")
plt.grid(True)
plt.show()

# =========================
# 7. FORECASTING INDIA MEDALS
# =========================
X = india["Year"].values.reshape(-1,1)
y = india["Total"].values

model = LinearRegression()
model.fit(X,y)

pred_2026 = model.predict([[2026]])
print("\n===== Forecast =====")
print("Predicted India total medals in 2026:", int(pred_2026[0]))

future_years = np.array([2030, 2040, 2050]).reshape(-1,1)
future_pred = model.predict(future_years)

for yr, val in zip([2030,2040,2050], future_pred):
    print(f"Predicted medals in {yr}: {int(val)}")

# Forecast Gold medals
y_gold = india["Gold"].values
model_gold = LinearRegression().fit(X, y_gold)
gold_2026 = model_gold.predict([[2026]])
print("Predicted India gold medals in 2026:", int(gold_2026[0]))

print("\n===== Analysis Completed Successfully =====")
