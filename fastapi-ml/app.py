from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel,Field,computed_field
from typing import Literal,Annotated
import pickle
import pandas as pd

import os

model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)
app = FastAPI()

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

    
@computed_field
@property
def Embarked_C(self) -> int:
    if self.Embarked_Q == 0 and self.Embarked_S == 0:
        return 1
    return 0


@computed_field
@property       
@computed_field
@property       
def features(self) -> list:
    return [
        self.Pclass,
        self.Sex,
        self.Age,
        self.SibSp,
        self.Parch,
        self.Fare,
        self.Embarked_Q,
        self.Embarked_S
    ]
@app.post("/predict")
def predict(data: InputData):
    df = pd.DataFrame([{
        "Pclass": data.Pclass,
        "Sex": data.Sex,
        "Age": data.Age,
        "SibSp": data.SibSp,
        "Parch": data.Parch,
        "Fare": data.Fare,
        "Embarked_Q": data.Embarked_Q,
        "Embarked_S": data.Embarked_S
    }])
    
    prediction = model.predict(df)[0]
    proba = model.predict_proba(df)[0].max()

    result = "Survived" if prediction == 1 else "Not Survived"

    return {
        "prediction": result,
        "confidence": float(proba)
    }