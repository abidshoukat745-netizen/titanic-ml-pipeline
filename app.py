# app.py
# FastAPI — serve the trained model as a REST API
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")  # Adjust if MLflow server is remote
mlflow.set_experiment("titanic_survival")  # Ensure this matches your training experiment

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.sklearn
import pandas as pd
import numpy as np
import uvicorn

app = FastAPI(title="Titanic Survival Predictor", version="1.0")

# ── Load model and scaler from MLflow ─────────────────────
# Replace with your actual run ID after training
RUN_ID = "0639659abefe42d6b5bd5e1531342453"

model  = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/model")
scaler = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/scaler")

# ── Input schema ───────────────────────────────────────────
class PassengerInput(BaseModel):
    Pclass:   int    # 1, 2, or 3
    Sex:      str    # "male" or "female"
    Age:      float
    SibSp:    int    # siblings/spouses aboard
    Parch:    int    # parents/children aboard
    Fare:     float
    Embarked: str    # "S", "C", or "Q"
    Name:     str    # needed for title extraction

# ── Output schema ──────────────────────────────────────────
class PredictionOutput(BaseModel):
    survived:    bool
    probability: float
    message:     str

# ── Health check ───────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "titanic_survival"}

# ── Prediction endpoint ────────────────────────────────────

@app.post("/predict", response_model=PredictionOutput)
@mlflow.trace
def predict(passenger: PassengerInput):
    try:
        # Build dataframe from input
        input_df = pd.DataFrame([passenger.dict()])

        # Preprocess using same function as training
        from preprocess import preprocess
        processed = preprocess(input_df)

        # Scale
        scaled = scaler.transform(processed)

        # Predict
        prediction = model.predict(scaled)[0]
        probability = model.predict_proba(scaled)[0][1]  # prob of survival

        return PredictionOutput(
            survived    = bool(prediction),
            probability = round(float(probability), 4),
            message     = "Survived!" if prediction else "Did not survive"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)