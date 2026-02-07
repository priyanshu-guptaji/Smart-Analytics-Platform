from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="Smart Analytics Platform API")

# Path to the trained model
MODEL_PATH = "modules/predictive_maintenance/model.pkl"

class MaintenanceInput(BaseModel):
    temperature: float
    pressure: float
    vibration: float
    operating_hours: int

@app.get("/")
def read_root():
    return {"message": "Welcome to the Smart Analytics Platform API"}

@app.post("/predict/maintenance")
def predict_maintenance(data: MaintenanceInput):
    """
    Predicts machine failure based on sensor inputs.
    """
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="Model file not found. Please train the model first.")
    
    model = joblib.load(MODEL_PATH)
    
    # Prepare input for prediction
    # Note: In a real app, we'd use the scaler saved during training.
    # TODO: Load and use the scaler object for better accuracy.
    input_data = np.array([[data.temperature, data.pressure, data.vibration, data.operating_hours]])
    
    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])
    
    return {
        "failure_predicted": bool(prediction),
        "failure_probability": round(probability, 4)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
