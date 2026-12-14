from fastapi.testclient import TestClient

from src.api import app

# Create a simulated browser/client to test our API without starting uvicorn
client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_valid_input():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.json()["predicted_class"] in [0, 1, 2]
    assert response.status_code == 200
    assert "predicted_class" in response.json()
    assert response.json()["predicted_class"] in [0, 1, 2]


def test_predict_invalid_negative_input():
    bad_payload = {
        "sepal_length": -5.0,  # Negative number should be blocked by Pydantic!
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_model_info_endpoint():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_type"] == "RandomForestClassifier"


def test_predict_batch_endpoint():
    batch_payload = {
        "items": [
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            {
                "sepal_length": 6.2,
                "sepal_width": 2.9,
                "petal_length": 4.3,
                "petal_width": 1.3,
            },
        ]
    }
    response = client.post("/predict-batch", json=batch_payload)
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["predictions"]) == 2
