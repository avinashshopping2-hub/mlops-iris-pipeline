import pandas as pd
from sklearn.datasets import load_iris

from src.logger import get_logger

logger = get_logger("DataLoader")


def load_data() -> pd.DataFrame:
    logger.info("Loading Iris dataset from scikit-learn...")
    iris = load_iris(as_frame=True)
    df = iris.frame
    logger.info(f"Dataset loaded successfully with shape: {df.shape}")
    return df
