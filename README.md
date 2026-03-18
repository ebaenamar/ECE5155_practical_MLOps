# EECE5155 — Practical MLOps for IoT
### Hands-On Seminar | Spring 2026

This repository contains all the Python scripts you will run during the MLOps hands-on session.
You will train a real activity recognition model on wearable sensor data, evaluate it correctly,
compare three algorithms against hardware constraints, simulate what happens when the model is
deployed to a different population, and retrain it.

---

## Prerequisites

**Python 3.9 or higher** is required.

### 1. Check your Python version

```bash
python --version          # Windows / Linux
python3 --version         # macOS
```

### 2. Install dependencies

Run this once before the session. The command is the same on all operating systems:

```bash
pip install scikit-learn pandas numpy matplotlib seaborn scipy
```

> **macOS/Linux:** If `pip` is not found, use `pip3 install ...`
>
> **Windows:** If you get a permissions error, open **Anaconda Prompt** or **PowerShell as Administrator**.

### 3. Verify the install

```python
import sklearn, pandas, numpy, matplotlib, seaborn, scipy
print("All packages OK")
```

If you see `All packages OK` with no errors, you are ready.

---

## Dataset

**UCI HAR — Human Activity Recognition Using Smartphones**

- Published by Anguita et al., University of Genova, 2013 (cited 3,000+ times)
- **30 subjects**, ages 19–48, smartphone strapped to the waist
- **6 activities**: WALKING, WALKING\_UPSTAIRS, WALKING\_DOWNSTAIRS, SITTING, STANDING, LAYING
- **50 Hz** sampling rate (accelerometer + gyroscope, 3 axes each)
- Each sample = a **2.56-second window** → **561 pre-computed features**
- **10,299 total samples**: 7,352 train (subjects 1–21) · 2,947 test (subjects 22–30)

The train/test split is **by person** — the 9 test subjects never appear in training.

### Download the dataset

Run this **once** before the session (requires internet, ~60 MB):

```bash
python step0_download.py
```

This creates four CSV files in the current directory:

| File | Shape | Description |
|---|---|---|
| `har_X_train.csv` | 7352 × 561 | Training features |
| `har_X_test.csv` | 2947 × 561 | Test features |
| `har_y_train.csv` | 7352 × 1 | Training labels (activity names) |
| `har_y_test.csv` | 2947 × 1 | Test labels (activity names) |

---

## Scripts — Run in Order

| Script | Step | What it does |
|---|---|---|
| `step0_download.py` | Setup | Download UCI HAR dataset → 4 CSV files |
| `step1_explore.py` | Part 1 | Visualize class balance and feature scatter |
| `step2_train.py` | Part 1 | Train Random Forest, print accuracy + classification report |
| `step3_split_trap.py` | Part 1 | Compare subject split vs random split — see the 5 pp gap |
| `step4_compare_models.py` | Part 2 | Compare k-NN / Random Forest / SVM on accuracy, speed, size |
| `step6_drift_sim.py` | Part 3 | Simulate distribution mismatch (elderly gait), plot accuracy decay |
| `step7_retrain.py` | Part 3 | Retrain on mixed data, verify recovery |

### Quick start (run everything in sequence)

```bash
python step0_download.py
python step1_explore.py
python step2_train.py
python step3_split_trap.py
python step4_compare_models.py
python step6_drift_sim.py
python step7_retrain.py
```

> **Note:** `step4_compare_models.py` takes 2–5 minutes because k-NN inference is slow on 2947 samples.
> `step2_train.py` takes 15–30 seconds for the Random Forest.

---

## Expected Outputs

### step2_train.py
```
Train: 7352 samples  |  Test: 2947 samples
Random Forest accuracy: 0.929

Classification report:
                    precision  recall  f1-score  support
LAYING                 0.99    1.00      0.99      537
SITTING                0.89    0.90      0.90      491
STANDING               0.91    0.90      0.91      532
WALKING                0.96    0.96      0.96      496
WALKING_DOWNSTAIRS     0.96    0.93      0.94      420
WALKING_UPSTAIRS       0.91    0.94      0.92      471
```

### step3_split_trap.py
```
Subject split:  0.929   <-- real deployment accuracy (new users)
Random split:   0.978   <-- inflated, do NOT report this
Gap: 0.049 percentage points
```

### step4_compare_models.py
```
Model                   Accuracy    Train   Infer/sample     Size
--------------------------------------------------------------------
k-NN (k=5)               0.884    ~0.1s      ~8ms      ~16000 kB
Random Forest            0.929    ~12s      ~0.05ms     ~5800 kB
SVM (linear)             0.963     ~4s      ~0.01ms        ~27 kB
```

### step6_drift_sim.py
```
Baseline accuracy (young adults): 0.963
  scale=1.00  acc=0.963
  scale=0.95  acc=0.951
  ...
  scale=0.75  acc=0.742   <-- elderly simulation
  scale=0.70  acc=0.672

Per-class recall at scale=0.75:
  LAYING                          recall=1.000
  SITTING                         recall=0.802
  STANDING                        recall=0.772
  WALKING                         recall=0.380
  WALKING_DOWNSTAIRS              recall=0.555
  WALKING_UPSTAIRS                recall=0.310
```

### step7_retrain.py
```
v1 on drifted (elderly): 0.741   <-- original model
v2 on drifted (elderly): 0.975   <-- retrained on mixed data
v2 on clean  (young):   0.977   <-- no regression on original population
```

---

## Take-Home Tasks

Due: **one week from the session, end of day (Canvas)**.

### Task 1 — Confusion Matrix and Feature Importance (25%)

Complete `task1_confusion_matrix.py`.

- Plot the confusion matrix for the SVM classifier → `confusion_matrix.png`
- Print the top-15 most important features by SVM coefficient magnitude
- Answer in your report:
  - Which activities are most confused?
  - Are the top features acceleration-based or gyroscope-based? Time-domain (`t`) or frequency-domain (`f`)?
  - What does that tell you about which sensor property matters most for activity recognition?

### Task 2 — KS-Test Drift Detection Without Labels (35%)

Complete `task2_ks_drift.py`.

- Run the Kolmogorov-Smirnov test on all 561 features (clean vs drifted test set)
- Report how many features are flagged (p < 0.05) for acceleration vs gyroscope columns
- Plot a bar chart of the top-20 features by KS statistic → `ks_drift_plot.png`
- Answer in your report (3 sentences): why do acceleration features drift more than gyroscope features?

### Task 3 — Apply the Loop to Your Own Project (40%)

No code required — design document only.

Apply the full MLOps pipeline to your semester project sensor system:

1. **Data**: what sensor, what signal, how many samples per class do you need?
2. **Algorithm**: which algorithm would you choose for your hardware constraints? Why?
3. **Distribution mismatch**: what difference between your training population and your deployment population could cause the model to fail on day one?
4. **Monitoring**: how would you detect that failure without ground-truth labels?

> This section feeds directly into your **final project report**.

---

## AI Policy

AI tools are encouraged on take-home tasks. In your write-up, include:
- What prompt you used
- What the AI got wrong
- What you had to fix or verify

Running AI-generated code without understanding it and submitting it will result in a failing grade on the task.

---

## Files Produced During the Session

| File | Produced by | Description |
|---|---|---|
| `har_X_train.csv` | step0 | Training features (7352 × 561) |
| `har_X_test.csv` | step0 | Test features (2947 × 561) |
| `har_y_train.csv` | step0 | Training labels |
| `har_y_test.csv` | step0 | Test labels |
| `class_balance.png` | step1 | Bar chart of samples per activity |
| `feature_scatter.png` | step1 | 2D scatter of two key features |
| `rf_model.pkl` | step2 | Saved Random Forest model |
| `drift_plot.png` | step6 | Accuracy vs scale factor curve |

---

## References

- Anguita, D. et al. "A public domain dataset for human activity recognition using smartphones." *ESANN 2013*.
- Menz, H.B. et al. "Acceleration patterns of the head and pelvis when walking are associated with risk of falling in community-dwelling older people." *J Gerontol A Biol Sci Med Sci*, 2003.
- Sculley, D. et al. "Machine learning: The high-interest credit card of technical debt." *NIPS 2014 SE4ML Workshop*.
- scikit-learn documentation: [https://scikit-learn.org](https://scikit-learn.org)

---

*EECE5155: Wireless Sensor Networks and the Internet of Things | Northeastern University | Spring 2026*
