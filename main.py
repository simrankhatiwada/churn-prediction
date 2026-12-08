from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()
model = joblib.load("churn_model.joblib")
columns = joblib.load("columns.joblib")

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def home():
    return {"message": "Churn API is running"}

@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])[columns]
    pred = model.predict(data)[0]
    prob = model.predict_proba(data)[0]
    classes = list(model.classes_)
    return {
        "prediction": pred,
        "churn_probability": round(float(prob[classes.index("Yes")]), 3),
    }