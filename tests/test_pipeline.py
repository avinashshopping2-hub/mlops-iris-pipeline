import pytest

from src.data_loader import load_data
from src.predict import make_prediction
from src.preprocess import preprocess_data


def test_data_loader():
    df = load_data()
    assert not df.empty, "Loaded DataFrame should not be empty"
    assert "target" in df.columns, "Target column is missing"


def test_preprocess_shapes():
    df = load_data()
    X_train, X_test, _y_train, _y_test, _ = preprocess_data(
        df, test_size=0.2, random_state=42
    )
    assert len(X_train) == 120
    assert len(X_test) == 30


def test_predict_invalid_features():
    with pytest.raises(ValueError):
        make_prediction([5.1, 3.5], model_path="models/rf_model.joblib")
