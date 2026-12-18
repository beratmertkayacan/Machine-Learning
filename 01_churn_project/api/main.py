from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.data import clean
from src.evaluate import customer_value, expected_value_rule
from src.train import MODEL_PATH

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@asynccontextmanager
async def lifespan(app):
    # Model sunucu açılırken bir kez yüklenir, her istekte diskten okunmaz
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Churn API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    X = clean(pd.DataFrame([customer.model_dump()]))   # eğitimdeki temizlikle aynı fonksiyon
    proba = app.state.model.predict_proba(X)[:, 1]
    return {
        "churn_probability": round(float(proba[0]), 4),
        "call_customer": bool(expected_value_rule(proba, customer_value(X))[0]),
    }
