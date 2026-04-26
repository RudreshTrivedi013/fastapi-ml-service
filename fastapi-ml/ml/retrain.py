import os
import pickle
import pandas as pd
from datetime import datetime

from ml.features import FeatureStore
# from ml.evaluation import evaluate_model, log_metrics 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "..", "data", "train.csv")
models_dir = os.path.join(base_dir, "..", "models")
config_path = os.path.join(base_dir, "..", "current_model.txt")


def retrain():
    from ml.evaluation import evaluate_model, log_metrics
    from ml.features import FeatureStore
    print("🔁 Starting retraining pipeline...")

    # Load data
    df = pd.read_csv(data_path)

    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    for col in ["Embarked_Q", "Embarked_S"]:
        if col not in df.columns:
            df[col] = 0

    y = df["Survived"]
    X = df.drop(columns=["Survived"])

    # Feature engineering
    fs = FeatureStore()
    X = fs.engineer_features(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Train new model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred, subgroups=X_test["Sex"])

    print("📊 New model metrics:", metrics)
    log_metrics(metrics)

    # Save new version
    os.makedirs(models_dir, exist_ok=True)

    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_model_path = os.path.join(models_dir, f"model_{version}.pkl")

    with open(new_model_path, "wb") as f:
        pickle.dump(model, f)

    # Activate model
    with open(config_path, "w") as f:
        f.write(f"models/model_{version}.pkl")

    print("✅ Retraining complete & model activated")

    return metrics, new_model_path