"""
Standalone training script for Part 4.
Trains the churn model from raw data and saves model.pkl.
Run: python train_model.py
"""
import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble      import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics       import roc_auc_score, f1_score

DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "Datasets",
    "d2c churn data package-20260615T094902Z-3-001",
    "d2c churn data package",
)

TARGET    = "churn_next_60d"
DROP_COLS = ["customer_id", "snapshot_date", TARGET, "split"]
CAT_COLS  = ["city_tier", "age_group", "acquisition_channel",
             "loyalty_tier", "preferred_category", "marketing_consent"]

print("Loading data...")
df = pd.read_csv(os.path.join(DATA_DIR, "rfm_modeling_snapshot.csv"))

NUM_COLS     = [c for c in df.columns if c not in DROP_COLS + CAT_COLS]
FEATURE_COLS = NUM_COLS + CAT_COLS

df_enc = df.copy()
le_map = {}
for col in CAT_COLS:
    df_enc[col] = df_enc[col].fillna("Unknown")
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))
    le_map[col] = le

df_enc["avg_rating_180d"] = df_enc["avg_rating_180d"].fillna(df_enc["avg_rating_180d"].median())

train = df_enc[df["split"] == "train"]
val   = df_enc[df["split"] == "validation"]

X_train, y_train = train[FEATURE_COLS], train[TARGET]
X_val,   y_val   = val[FEATURE_COLS],   val[TARGET]

print("Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=10,
    class_weight="balanced", random_state=42, n_jobs=-1,
)
model.fit(X_train, y_train)

val_prob = model.predict_proba(X_val)[:, 1]
THRESHOLD = 0.4433
print(f"Val AUC-ROC: {roc_auc_score(y_val, val_prob):.4f}")

artifact = {
    "model":        model,
    "feature_cols": FEATURE_COLS,
    "threshold":    THRESHOLD,
    "le_map":       le_map,
    "cat_cols":     CAT_COLS,
    "num_cols":     NUM_COLS,
}
with open("model.pkl", "wb") as f:
    pickle.dump(artifact, f)
print("Saved model.pkl")
