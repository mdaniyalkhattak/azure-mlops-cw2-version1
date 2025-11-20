import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
import joblib
import json
import os

# ---------- Config ----------
INPUT = "data/raw/dataset.csv"
OUTPUT_DIR = "models"
TEST_SIZE = 0.2
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Load Data ----------
df = pd.read_csv(INPUT)

# ---------- Preprocessing ----------
df['Throughput'] = (df['Total Length of Fwd Packets'] + df['Total Length of Bwd Packets']) / (df['Flow Duration'] + 1)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
df.replace([np.inf, -np.inf], np.nan, inplace=True)
max_float32 = np.finfo(np.float32).max / 1000
df = df.clip(lower=-max_float32, upper=max_float32)

# ---------- Features / Target ----------
if 'Label' not in df.columns:
    df['Label'] = 0
X = df.drop(columns=['Label'])
y = df['Label']

# ---------- Detect Task ----------
def detect_task(y):
    if y.dtype.kind in 'O':
        return "classification"
    unique_vals = y.dropna().unique()
    if len(unique_vals) > 20:
        non_int = any(abs(x - int(x)) > 1e-9 for x in unique_vals)
        return "regression" if non_int else "classification"
    else:
        return "classification"

task = detect_task(y)
print("Detected task:", task)

# ---------- Train/Test Split ----------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

# ---------- Train Model ----------
if task == "classification":
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
else:
    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)

model.fit(X_train, y_train)

# ---------- Evaluate ----------
preds = model.predict(X_val)
if task == "classification":
    metrics = {
        "val_accuracy": float(accuracy_score(y_val, preds)),
        "val_f1_weighted": float(f1_score(y_val, preds, average="weighted"))
    }
else:
    metrics = {
        "val_mse": float(mean_squared_error(y_val, preds)),
        "val_r2": float(r2_score(y_val, preds))
    }

print("Evaluation metrics:", metrics)

# ---------- Save Model ----------
model_path = os.path.join(OUTPUT_DIR, "model_singlefile.joblib")
joblib.dump(model, model_path)
metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"Model saved to {model_path}")
print(f"Metrics saved to {metrics_path}")
