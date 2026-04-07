# %% [markdown]
# # FraudShield — Exploratory Data Analysis
# Run with: jupyter nbconvert --to notebook --execute notebooks/01_eda.py

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_parquet("data/raw/transactions.parquet")
print(f"Shape: {df.shape}")
print(f"Fraud rate: {df['label'].mean():.2%}")
print(df.describe().T.round(2))

# %% [markdown]
# ## Fraud vs Legit — Amount Distribution
# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, log_scale in zip(axes, [False, True]):
    for label, grp in df.groupby("label"):
        name = "Fraud" if label else "Legit"
        grp["amount"].plot.hist(bins=60, alpha=0.6, label=name, ax=ax)
    if log_scale:
        ax.set_xscale("log")
        ax.set_title("Amount Distribution (log scale)")
    else:
        ax.set_title("Amount Distribution")
    ax.legend()
plt.tight_layout()
plt.savefig("data/processed/eda_amount_distribution.png", dpi=150)
plt.show()

# %% [markdown]
# ## Hourly Fraud Pattern
# %%
hourly = df.groupby("hour")["label"].mean().reset_index()
plt.figure(figsize=(12, 4))
plt.bar(hourly["hour"], hourly["label"], color="crimson", alpha=0.8)
plt.xlabel("Hour of Day")
plt.ylabel("Fraud Rate")
plt.title("Fraud Rate by Hour — Night hours (0-5) show elevated risk")
plt.savefig("data/processed/eda_hourly_fraud.png", dpi=150)
plt.show()
