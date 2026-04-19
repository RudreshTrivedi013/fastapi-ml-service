# import datetime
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

predictions = []
train_age_mean = 29
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)
app = FastAPI()


@app.middleware("http")
async def log_requests(request, call_next):
    start = time.time()
    
    response = await call_next(request)
    
    duration = time.time() - start
    print(f"{request.method} {request.url} took {duration:.4f}s")
    
    return response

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

@app.post("/predict")
def predict(data: InputData):

    try:
        df = pd.DataFrame([data.model_dump()])

        prediction = model.predict(df)[0]
        proba = model.predict_proba(df)[0].max()

        result = "Survived" if prediction == 1 else "Not Survived"

        # -------- LOGGING --------
        log_data = {
            "time": datetime.now().isoformat(),
            "input": data.model_dump(),
            "prediction": result,
            "confidence": float(proba)
        }

        print(json.dumps(log_data))

        # -------- MONITORING --------
        predictions.append(float(proba))

        print("Mean confidence:", np.mean(predictions))
        print("Std confidence:", np.std(predictions))

        # -------- DRIFT CHECK --------
        if abs(data.Age - train_age_mean) > 20:
            print("⚠️ Possible data drift detected")

        return {
            "prediction": result,
            "confidence": float(proba)
        }

    except Exception as e:
        return {"error": str(e)}