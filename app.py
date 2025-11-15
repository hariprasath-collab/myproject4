from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle
import uvicorn

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

app = FastAPI(title="Simple Diabetes Prediction API")

class DiabetesInput(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float

@app.post("/predict")
def predict(data: DiabetesInput):
    values = np.array([[ 
        data.Pregnancies,
        data.Glucose,
        data.BloodPressure,
        data.SkinThickness,
        data.Insulin,
        data.BMI,
        data.DiabetesPedigreeFunction,
        data.Age
    ]])

    values_scaled = scaler.transform(values)
    pred = model.predict(values_scaled)[0]

    if pred == 1:
        return {"result": "High Chance of Diabetes"}
    return {"result": "Low Chance of Diabetes"}

@app.get("/")
def home():
    return {"message": "Diabetes Prediction API is Running!"}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000)

