"""Synthetic-but-realistic healthcare data for two disease tasks.

IMPORTANT: The data generated here is SYNTHETIC. Feature names/ranges mimic
well-known public datasets (Pima Indians Diabetes, UCI Heart Disease) so the
pipeline behaves realistically, but no real patient records are used.

To use real data later, replace `make_hospital_data()` with per-hospital CSV
loading that returns the same structure:
    [{"name": str, "X": float array (n, n_features), "y": int array (n,)}, ...]
Everything else (training, privacy, web app) stays unchanged.
"""
import numpy as np

HOSPITALS = [
    ("Hospital A (City General)", 520),
    ("Hospital B (Urban Medical)", 460),
    ("Hospital C (Regional)", 410),
    ("Hospital D (District)", 360),
    ("Hospital E (Suburban)", 300),
    ("Hospital F (Rural Care)", 260),
    ("Hospital G (Community)", 210),
    ("Hospital H (Small Clinic)", 160),
]

DISEASES = {
    "diabetes": {
        "label": "Diabetes",
        "features": ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                     "Insulin", "BMI", "DiabetesPedigree", "Age"],
        "units": ["count", "mg/dL", "mm Hg", "mm", "mu U/mL", "kg/m2", "score", "years"],
        # reference mean/std used for standardisation (fixed, public-knowledge-like)
        "mean": np.array([3.8, 121.0, 69.0, 21.0, 80.0, 32.0, 0.47, 33.0]),
        "std": np.array([3.4, 32.0, 19.0, 16.0, 115.0, 8.0, 0.33, 12.0]),
        "defaults": [2, 120, 70, 25, 90, 28.5, 0.45, 35],
        "ranges": [(0, 17), (50, 220), (40, 130), (5, 60), (10, 400),
                   (16, 55), (0.05, 2.0), (18, 90)],
    },
    "heart": {
        "label": "Heart Disease",
        "features": ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
                     "FastingBloodSugar", "RestingECG", "MaxHeartRate",
                     "ExerciseAngina", "Oldpeak", "ST_Slope"],
        "units": ["years", "1=male 0=female", "0-3", "mm Hg", "mg/dL",
                  "1=yes 0=no", "0-2", "bpm", "1=yes 0=no", "mm", "0-2"],
        "mean": np.array([54.0, 0.68, 1.2, 132.0, 246.0, 0.15, 0.53, 150.0, 0.33, 1.04, 1.4]),
        "std": np.array([9.0, 0.47, 1.0, 18.0, 52.0, 0.36, 0.53, 23.0, 0.47, 1.16, 0.6]),
        "defaults": [55, 1, 2, 130, 240, 0, 1, 150, 0, 1.0, 1],
        "ranges": [(25, 85), (0, 1), (0, 3), (90, 200), (120, 420), (0, 1),
                   (0, 2), (70, 210), (0, 1), (0, 6), (0, 2)],
    },
}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _generate(disease, n, rng, shift, prevalence_shift):
    """Generate n synthetic patients. `shift` (per-feature, in std units) and
    `prevalence_shift` make each hospital non-IID: different patient mixes and
    different disease rates, like real hospitals."""
    cfg = DISEASES[disease]
    d = len(cfg["features"])
    # latent standardised features with mild correlation
    base = rng.normal(size=(n, d))
    common = rng.normal(size=(n, 1)) * 0.35
    z = base * 0.94 + common + shift
    if disease == "diabetes":
        w = np.array([0.15, 1.05, 0.25, 0.05, -0.10, 0.65, 0.35, 0.45])
        logit = z @ w + 0.35 * np.maximum(z[:, 1] - 0.5, 0) ** 2 \
            + 0.25 * np.maximum(z[:, 5] - 0.5, 0) - 1.55 + prevalence_shift
    else:
        w = np.array([0.55, 0.45, 0.75, 0.30, 0.35, 0.15, 0.20, -0.65, 0.70, 0.60, 0.40])
        logit = z @ w + 0.30 * np.maximum(z[:, 9], 0) ** 1.5 \
            - 0.20 * np.maximum(-z[:, 7], 0) - 1.35 + prevalence_shift
    y = (rng.random(n) < _sigmoid(logit)).astype(int)
    X = cfg["mean"] + z * cfg["std"]
    # clip to realistic ranges; round count/binary features
    for j, (lo, hi) in enumerate(cfg["ranges"]):
        X[:, j] = np.clip(X[:, j], lo, hi)
    if disease == "diabetes":
        X[:, 0] = np.round(X[:, 0])
    else:
        for j in (1, 2, 5, 6, 8, 10):
            X[:, j] = np.round(np.clip(X[:, j], *cfg["ranges"][j]))
    return X, y


def make_hospital_data(disease, seed=42):
    """Return (hospitals, X_test, y_test). Hospitals hold private data;
    the test set is a common held-out set used only for evaluation."""
    rng = np.random.default_rng(seed + (0 if disease == "diabetes" else 1000))
    d = len(DISEASES[disease]["features"])
    hospitals = []
    for i, (name, n) in enumerate(HOSPITALS):
        shift = rng.normal(0, 0.35, size=d)          # patient-mix shift (non-IID)
        prevalence_shift = rng.normal(0, 0.45)        # disease-rate shift
        X, y = _generate(disease, n, rng, shift, prevalence_shift)
        hospitals.append({"name": name, "X": X, "y": y})
    X_test, y_test = _generate(disease, 900, rng, np.zeros(d), 0.0)
    return hospitals, X_test, y_test


def scale(disease, X):
    cfg = DISEASES[disease]
    return (np.asarray(X, dtype=float) - cfg["mean"]) / cfg["std"]
