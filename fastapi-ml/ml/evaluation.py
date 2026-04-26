from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
from datetime import datetime
import os
# from ml.retrain import retrain
def should_retrain(metrics, threshold=0.75):
    return metrics["f1"] < threshold


def log_metrics(metrics, latency=None):
    print("Logging metrics:", metrics)


def evaluate_model(y_true, y_pred, subgroups=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

    # -------- fairness --------
    if subgroups is not None:
        unique_groups = pd.Series(subgroups).unique()

        for group in unique_groups:
            mask = subgroups == group
            if sum(mask) > 0:
                metrics[f"f1_group_{group}"] = f1_score(y_true[mask], y_pred[mask])

    return metrics


def log_metrics(metrics, latency=None, file_path="metrics.csv"):
    timestamp = datetime.now()

    df = pd.DataFrame([metrics])
    df["timestamp"] = timestamp

    if latency is not None:
        df["latency"] = latency

    file_exists = os.path.exists(file_path)
    df.to_csv(file_path, mode="a", header=not file_exists, index=False)


def should_retrain(metrics, threshold=0.75):
    return metrics["f1"] < threshold

def check_and_retrain(metrics):
    if should_retrain(metrics):
        print("🚨 F1 dropped → triggering retrain")
        return retrain()
    else:
        print("✅ Model is stable")
        return None