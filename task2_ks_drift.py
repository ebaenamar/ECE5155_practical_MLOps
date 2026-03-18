"""
task2_ks_drift.py  (Take-Home Task 2 — 35%)
============================================
Starter script. Complete the TODOs below.

Goal: detect distribution drift WITHOUT accuracy labels using the
Kolmogorov-Smirnov (KS) test.

In a real hospital deployment you do not know the ground-truth labels
in real time. You can only observe the input feature distributions.
The KS test compares two distributions and flags if they differ significantly.

Setup:
  reference distribution  = original test set (young adults, scale=1.0)
  current distribution    = drifted test set  (elderly simulation, scale=0.75)

Questions to answer in your report:
  - How many of the 561 features are flagged as drifted (p < 0.05)?
  - Compute the flagging rate separately for acceleration features
    ('Acc' in column name) and gyroscope-only features ('Gyro' in name,
    'Acc' NOT in name). Which group drifts more? Why?
  - Plot a bar chart of the top-20 features by KS statistic (colored red if drifted).
    Save as ks_drift_plot.png.

Deliverables:
  - ks_drift_plot.png
  - Count table (printed or in report)
  - 3-sentence analysis explaining which sensor type drifts and why
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

X_train = pd.read_csv("har_X_train.csv")
X_test  = pd.read_csv("har_X_test.csv")
y_test  = pd.read_csv("har_y_test.csv").squeeze()

# Build drifted test set (scale acceleration features by 0.75)
acc_cols = [c for c in X_train.columns if "Acc" in c]
rng = np.random.default_rng(7)
X_drifted = X_test.copy()
X_drifted[acc_cols] = X_drifted[acc_cols] * 0.75
X_drifted = X_drifted + rng.normal(0, 0.03 * (1.2 - 0.75), X_drifted.shape)

# --- TODO 1: Run KS test on all 561 features ---
# For each column, compare X_test[col] vs X_drifted[col] using ks_2samp
# Store: column name, KS statistic, p-value, whether drifted (p < 0.05)
# Hint:
#   results = []
#   for col in X_test.columns:
#       stat, p = ks_2samp(X_test[col].values, X_drifted[col].values)
#       results.append({"feature": col, "KS": stat, "p": p, "drifted": p < 0.05})
#   df_ks = pd.DataFrame(results)

# YOUR CODE HERE


# --- TODO 2: Compute flagging rates per sensor type ---
# acc_flagged   = features with 'Acc' in name that are drifted
# gyro_flagged  = features with 'Gyro' in name (and 'Acc' NOT in name) that are drifted
# Print counts and rates

# YOUR CODE HERE


# --- TODO 3: Plot top-20 features by KS statistic ---
# Color red if drifted (p < 0.05), grey otherwise
# Save as ks_drift_plot.png

# YOUR CODE HERE


print("Done.")
