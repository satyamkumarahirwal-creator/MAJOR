"""Privacy attack demo: gradient/update inversion.

For a logistic-regression model trained on ONE patient, the gradient is
g = (p - y) * x. An attacker who sees g and knows/guesses (p - y) can
recover the patient's feature vector x exactly: x = g / (p - y).
We measure reconstruction error with no protection vs with DP noise added
to the shared update. This is a simple, honest, measurable demonstration
of why raw updates must not be shared unprotected."""
import numpy as np
from .model import predict_proba


def inversion_demo(params, X, y, noise_levels=(0.0, 0.02, 0.05, 0.1, 0.2),
                   seed=3, max_samples=200):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(max_samples, len(y)), replace=False)
    results = []
    for sigma in noise_levels:
        errors, cosines = [], []
        for i in idx:
            x, label = X[i], y[i]
            p = float(predict_proba(params, x.reshape(1, -1))[0])
            coeff = p - label
            if abs(coeff) < 0.05:      # attacker needs a usable coefficient
                continue
            grad = coeff * x
            shared = grad + (rng.normal(0, sigma, size=x.shape) if sigma else 0)
            x_hat = shared / coeff     # attacker's reconstruction
            errors.append(float(np.mean((x_hat - x) ** 2)))
            denom = np.linalg.norm(x_hat) * np.linalg.norm(x)
            cosines.append(float(x_hat @ x / denom) if denom else 0.0)
        results.append({
            "noise_sigma": sigma,
            "reconstruction_mse": round(float(np.mean(errors)), 4),
            "cosine_similarity": round(float(np.mean(cosines)), 4),
            "samples": len(errors),
        })
    return results
