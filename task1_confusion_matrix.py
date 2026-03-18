"""
task1_confusion_matrix.py  (Take-Home Task 1 — 25%)
=====================================================
Starter script. Complete the TODOs below.

Goal:
  1. Plot the confusion matrix for the SVM classifier
  2. Print the top-15 most important features by SVM coefficient magnitude

Questions to answer in your report:
  - Which two activities are most confused? Does this match the scatter plot?
  - Are the top-15 features acceleration-based or gyroscope-based?
  - Are they time-domain or frequency-domain? (features starting with 't' vs 'f')
  - What does that tell you about which sensor property matters most for HAR?

Deliverables:
  - confusion_matrix.png
  - Top-15 feature table (printed or saved)
  - Written answers (3-5 sentences per question)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

X_train = pd.read_csv("har_X_train.csv")
X_test  = pd.read_csv("har_X_test.csv")
y_train = pd.read_csv("har_y_train.csv").squeeze()
y_test  = pd.read_csv("har_y_test.csv").squeeze()

# Train SVM
scaler = StandardScaler().fit(X_train)
svm    = LinearSVC(max_iter=2000, random_state=42)
svm.fit(scaler.transform(X_train), y_train)
preds = svm.predict(scaler.transform(X_test))

# --- TODO 1: Plot confusion matrix ---
# Use ConfusionMatrixDisplay from sklearn.metrics
# Save to confusion_matrix.png
# Hint:
#   cm = confusion_matrix(y_test, preds, labels=sorted(y_test.unique()))
#   disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y_test.unique()))
#   disp.plot(xticks_rotation=45)
#   plt.tight_layout(); plt.savefig("confusion_matrix.png"); plt.close()

# YOUR CODE HERE


# --- TODO 2: Top-15 features by SVM coefficient magnitude ---
# svm.coef_ has shape (n_classes, n_features)
# Average the absolute values across classes to get feature importance
# Print the top 15 with their names and importance scores
# Hint:
#   coef_importance = np.abs(svm.coef_).mean(axis=0)
#   top15_idx = np.argsort(coef_importance)[::-1][:15]
#   for i in top15_idx:
#       print(f"{X_train.columns[i]:<42}  {coef_importance[i]:.4f}")

# YOUR CODE HERE


print("Done.")
