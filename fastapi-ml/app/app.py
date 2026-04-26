
from datetime import datetime
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import numpy as np
from pydantic import BaseModel,Field,computed_field
import json
from typing import Literal,Annotated
import pickle
import pandas as pd
import time
import os
# from features import FeatureStore
# from evaluation import log_metrics
from ml.features import FeatureStore
from ml.evaluation import log_metrics
app = FastAPI()
predictions = []
train_age_mean = 29
def load_model():
    base_dir = os.path.dirname(__file__)
    config_path = os.path.join(base_dir, "..", "current_model.txt")

    with open(config_path, "r") as f:
        relative_path = f.read().strip()

    model_path = os.path.join(base_dir, "..", relative_path)

    with open(model_path, "rb") as f:
        return pickle.load(f)

model = load_model()


@app.middleware("http")
async def log_requests(request, call_next):
    response = await call_next(request)
    return response

# routes
@app.get("/")
def home():
    return {"message": "API running"}

#pydantic model for input data
class InputData(BaseModel):
    Pclass: Annotated[int, Field(ge=1, le=3, description="Passenger class (1, 2, 3)")]
    
    Sex: Annotated[int, Field(ge=0, le=1, description="0 = male, 1 = female")]
    
    Age: Annotated[float, Field(ge=0, le=120, description="Age must be between 0 and 120")]
    
    SibSp: Annotated[int, Field(ge=0, le=10, description="Number of siblings/spouses aboard")]
    
    Parch: Annotated[int, Field(ge=0, le=10, description="Number of parents/children aboard")]
    
    Fare: Annotated[float, Field(ge=0, description="Fare must be non-negative")]
    
    Embarked_Q: Annotated[int, Field(ge=0, le=1, description="1 if embarked at Q, else 0")]
    
    Embarked_S: Annotated[int, Field(ge=0, le=1, description="1 if embarked at S, else 0")]

        
    

   
    
    

@app.get("/")
def home():
    return {"message": "working"}

@app.post("/reload-model")
def reload_model():
    global model
    model = load_model()
    return {"message": "Model reloaded successfully"}

@app.post("/predict")
def predict(data: InputData):

    try:
        start = time.time()

        raw = data.model_dump()

        # ✅ USE SAME FEATURE PIPELINE
        fs = FeatureStore()
        df = fs.engineer_features(raw)

        prediction = model.predict(df)[0]
        proba = model.predict_proba(df)[0].max()

        latency = time.time() - start

        result = "Survived" if prediction == 1 else "Not Survived"

        # ✅ Proper logging (Week 8)
        log_metrics(
            {
                "prediction": int(prediction),
                "confidence": float(proba)
            },
            latency=latency
        )

        return {
            "prediction": result,
            "confidence": float(proba),
            "latency": latency
        }

    except Exception as e:
        return {"error": str(e)}