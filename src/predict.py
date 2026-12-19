"""Load the saved federated global models and predict patient risk."""
import os
import numpy as np
from .data import DISEASES, scale
from .model import predict_proba

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "results",
                          "global_models.npz")
_cache = {}


def load_models(path=MODEL_PATH):
    if "models" not in _cache:
        data = np.load(path)
        models = {}
        for disease in DISEASES:
            params, i = [], 0
            while f"{disease}_w{i}" in data:
                params.append(data[f"{disease}_w{i}"])
                i += 1
            models[disease] = params
        _cache["models"] = models
    return _cache["models"]


def predict_risk(disease, feature_values, path=MODEL_PATH):
    """feature_values: list of raw patient values in DISEASES order.
    Returns risk probability in [0, 1]."""
    if disease not in DISEASES:
        raise ValueError(f"Unknown disease: {disease}")
    values = [float(v) for v in feature_values]
    expected = len(DISEASES[disease]["features"])
    if len(values) != expected:
        raise ValueError(f"Expected {expected} values, got {len(values)}")
    params = load_models(path)[disease]
    X = scale(disease, np.array(values).reshape(1, -1))
    return float(predict_proba(params, X)[0])


def risk_level(prob):
    if prob < 0.35:
        return "Low"
    if prob < 0.65:
        return "Medium"
    return "High"
