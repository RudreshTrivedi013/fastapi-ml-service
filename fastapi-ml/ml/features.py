import pandas as pd
import numpy as np

class FeatureStore:
    def __init__(self, storage_path="feature_store"):
        self.path = storage_path

    def engineer_features(self, data):
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()

        df["Age_normalized"] = (df["Age"] - 30) / 20
        df["Fare_log"] = np.log1p(df["Fare"])

        return df

    def save_features(self, df, version="v1"):
        df.to_parquet(f"{self.path}/features_{version}.parquet")

    def load_features(self, version="v1"):
        return pd.read_parquet(f"{self.path}/features_{version}.parquet")