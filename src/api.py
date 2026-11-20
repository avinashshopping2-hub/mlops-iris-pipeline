from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import yaml
from src.predict import make_prediction

# Load config to find where the trained model is saved
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODEL_PATH = config["model"]["save_path"]

# Initialize the FastAPI app
app = FastAPI(title="Iris ML Inference API", version="1.0.0")

# Pydantic schema: automatically validates incoming data!
class FlowerInput(BaseModel):
    sepal_length: float = Field(..., gt=0, example=5.1)
    sepal_width: float = Field(..., gt=0, example=3.5)
    petal_length: float = Field(..., gt=0, example=1.4)
    petal_width: float = Field(..., gt=0, example=0.2)
    
@app.get("/")
def root():
    return {"message": "Iris ML API is running. Visit /docs to test predictions."}

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_path": MODEL_PATH}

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
        return {"predicted_class": prediction}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
