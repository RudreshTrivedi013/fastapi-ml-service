import os
import pandas as pd
import pickle
from datetime import datetime
import requests

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from features import FeatureStore
from evaluation import evaluate_model, log_metrics
from evaluation import check_and_retrain

# 📁 Base directory
base_dir = os.path.dirname(__file__)

# 📁 Paths
data_path = os.path.join(base_dir, "..", "data", "train.csv")
models_dir = os.path.join(base_dir, "..", "models")
config_path = os.path.join(base_dir, "..", "current_model.txt")

# 📊 Load dataset
df = pd.read_csv(data_path)

# 🧹 Clean data
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# 🔢 Encode categorical
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

# Ensure columns exist
for col in ["Embarked_Q", "Embarked_S"]:
    if col not in df.columns:
        df[col] = 0

# 🎯 Split features/target
y = df["Survived"]
X = df.drop(columns=["Survived"])

# ⚙️ Feature engineering
fs = FeatureStore()
X = fs.engineer_features(X)

# 🔀 Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 🤖 Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 📈 Evaluate
y_pred = model.predict(X_test)
metrics = evaluate_model(y_test, y_pred, subgroups=X_test["Sex"])

print("METRICS:", metrics)
log_metrics(metrics)
check_and_retrain(metrics)
# 💾 Save model (dynamic versioning)
os.makedirs(models_dir, exist_ok=True)

filename = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
model_path = os.path.join(models_dir, filename)

with open(model_path, "wb") as f:
    pickle.dump(model, f)

# 🔁 Update current model pointer
with open(config_path, "w") as f:
    f.write(f"models/{filename}")

print(f"✅ Model saved as {filename} and set as active")

# 🔄 Reload API model (optional)
try:
    requests.post("http://127.0.0.1:8000/reload-model")
    print("✅ API model reloaded")
except Exception:
    print("⚠️ API not running, skipped reload")