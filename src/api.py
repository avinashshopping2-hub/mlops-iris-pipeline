import os
import time

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.logger import get_logger
from src.predict import make_prediction

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development")
MODEL_PATH = os.getenv("MODEL_PATH", "models/rf_model.joblib")
logger = get_logger("FastAPI-Service")

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

app = FastAPI(title="Iris ML Inference API", version="1.2.0")

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000
    logger.info(
        f"Method={request.method} Path={request.url.path} "
        f"Status={response.status_code} Latency={duration_ms:.2f}ms"
    )
    return response

class FlowerInput(BaseModel):
    sepal_length: float = Field(..., gt=0, json_schema_extra={"example": 5.1})
    sepal_width: float = Field(..., gt=0, json_schema_extra={"example": 3.5})
    petal_length: float = Field(..., gt=0, json_schema_extra={"example": 1.4})
    petal_width: float = Field(..., gt=0, json_schema_extra={"example": 0.2})

class BatchFlowerInput(BaseModel):
    items: list[FlowerInput]

@app.get("/")
def root():
    return {"message": "Iris ML API is running", "environment": APP_ENV}

@app.get("/health")
def health_check():
    return {"status": "healthy", "environment": APP_ENV, "model_path": MODEL_PATH}

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "version": "1.2.0",
        "hyperparameters": config["model"],
        "artifact_exists": os.path.exists(MODEL_PATH),
    }

@app.post("/predict")
def predict(flower: FlowerInput):
    try:
        features = [
            flower.sepal_length,
            flower.sepal_width,
            flower.petal_length,
            flower.petal_width,
        ]
        prediction = make_prediction(features, model_path=MODEL_PATH)
        return {"predicted_class": prediction, "environment": APP_ENV}
    except FileNotFoundError as e:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-batch")
def predict_batch(batch: BatchFlowerInput):
    try:
        predictions = []
        for flower in batch.items:
            features = [
                flower.sepal_length,
                flower.sepal_width,
                flower.petal_length,
                flower.petal_width,
            ]
            predictions.append(make_prediction(features, model_path=MODEL_PATH))
        return {"count": len(predictions), "predictions": predictions}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
