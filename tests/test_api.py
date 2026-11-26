def test_model_info_endpoint():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_type"] == "RandomForestClassifier"

def test_predict_batch_endpoint():
    batch_payload = {
        "items": [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
            {"sepal_length": 6.2, "sepal_width": 2.9, "petal_length": 4.3, "petal_width": 1.3},
        ]
    }
    response = client.post("/predict-batch", json=batch_payload)
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["predictions"]) == 2
