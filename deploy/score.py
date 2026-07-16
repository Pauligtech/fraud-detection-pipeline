import os
import json
import pandas as pd
import mlflow.sklearn

FRAUD_BLOCK_THRESHOLD = 0.90   # probability at/above this -> block
FRAUD_REVIEW_THRESHOLD = 0.50  # probability at/above this -> flag for review


def init():
    """Called once when the container starts."""
    global model

    model_dir = os.getenv("AZUREML_MODEL_DIR")
    if model_dir is None:
        raise RuntimeError("AZUREML_MODEL_DIR is not set")

    # AZUREML_MODEL_DIR points at the model asset root; the actual MLflow
    # model (MLmodel file) may be nested one level down depending on how
    # it was registered, so walk to find it.
    resolved_dir = model_dir
    for root, _dirs, files in os.walk(model_dir):
        if "MLmodel" in files:
            resolved_dir = root
            break

    model = mlflow.sklearn.load_model(resolved_dir)
    print(f"Model loaded from {resolved_dir}")


def _decide(prob: float) -> str:
    if prob >= FRAUD_BLOCK_THRESHOLD:
        return "block"
    if prob >= FRAUD_REVIEW_THRESHOLD:
        return "flag_for_review"
    return "approve"


def run(raw_data):
    """Called on every scoring request. raw_data is a JSON string."""
    try:
        payload = json.loads(raw_data)
        records = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
        df = pd.DataFrame(records)

        # Model was trained on all columns except "Class" — drop it if present
        # (e.g. if the caller accidentally includes ground truth).
        df = df.drop(columns=["Class"], errors="ignore")

        probs = model.predict_proba(df)[:, 1]

        results = []
        for prob in probs.tolist():
            results.append({
                "fraud_probability": round(prob, 4),
                "decision": _decide(prob),
            })

        return {"predictions": results}

    except Exception as e:
        return {"error": str(e)}
