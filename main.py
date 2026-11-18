import yaml

from src.data_loader import load_data
from src.logger import get_logger
from src.predict import make_prediction
from src.preprocess import preprocess_data
from src.train import train_and_evaluate


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


if __name__ == "__main__":
    config = load_config()
    logger = get_logger("MainPipeline", config["logging"]["log_file"])

    logger.info("=== Starting MLOps Day 1 Pipeline ===")
    df = load_data()

    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        df=df,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
    )

    train_and_evaluate(
        X_train, X_test, y_train, y_test, scaler, model_cfg=config["model"]
    )

    # Test inference on one sample flower measurement
    sample_flower = [5.1, 3.5, 1.4, 0.2]
    make_prediction(sample_flower, model_path=config["model"]["save_path"])
    logger.info("=== Pipeline Finished Successfully ===")
