import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.logger import get_logger

logger = get_logger("Preprocessor")


def preprocess_data(df: pd.DataFrame, test_size: float, random_state: int):
    logger.info("Starting data preprocessing and train-test split...")
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(
        f"Split complete. Train shape: {X_train.shape}, Test shape: {X_test.shape}"
    )
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
