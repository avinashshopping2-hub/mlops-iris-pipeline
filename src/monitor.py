import pandas as pd

from src.logger import get_logger

logger = get_logger("Drift-Monitor")


def detect_data_drift(
    reference_path: str = "data/iris.csv",
    current_df: pd.DataFrame | None = None,
    z_threshold: float = 2.0,
) -> dict:
    ref_df = pd.read_csv(reference_path)
    feature_cols = [col for col in ref_df.columns if col != "target"]

    if current_df is None:
        # Simulate slightly shifted incoming production traffic for testing
        current_df = ref_df[feature_cols].copy()
        current_df["petal length (cm)"] = current_df["petal length (cm)"] + 3.5

    drift_report = {}
    any_drift = False

    for col in feature_cols:
        ref_mean = ref_df[col].mean()
        ref_std = ref_df[col].std() or 1e-6
        curr_mean = current_df[col].mean()

        z_score = abs(curr_mean - ref_mean) / ref_std
        drifted = bool(z_score > z_threshold)
        if drifted:
            any_drift = True

        drift_report[col] = {
            "ref_mean": round(float(ref_mean), 3),
            "curr_mean": round(float(curr_mean), 3),
            "z_score": round(float(z_score), 3),
            "drift_detected": drifted,
        }

    if any_drift:
        logger.warning(f"DATA DRIFT DETECTED! Report: {drift_report}")
    else:
        logger.info("No data drift detected. Input distribution is healthy.")

    return {"drift_detected": any_drift, "features": drift_report}


if __name__ == "__main__":
    detect_data_drift()
