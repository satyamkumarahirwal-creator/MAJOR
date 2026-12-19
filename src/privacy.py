"""Privacy mechanisms (simulations, clearly documented):

1. Differential Privacy (DP): each hospital's model update is clipped to a
   maximum L2 norm, then Gaussian noise is added. This bounds how much any
   single patient can influence the shared update.
2. Secure Aggregation: hospitals pairwise-mask their updates with random
   masks that cancel out in the sum, so the server only ever sees the TOTAL
   of all updates, never any individual hospital's update.
"""
import numpy as np
from .model import flatten, unflatten, norm


def clip_update(update, clip_norm=1.0):
    n = norm(update)
    if n > clip_norm:
        factor = clip_norm / n
        return [u * factor for u in update]
    return [u.copy() for u in update]


def add_dp_noise(update, clip_norm=1.0, noise_multiplier=1.0, n_clients=8, rng=None):
    """Gaussian mechanism. Noise std per coordinate =
    noise_multiplier * clip_norm / n_clients (noise is calibrated to the
    clipped sensitivity and shrinks as more hospitals participate)."""
    rng = rng or np.random.default_rng()
    sigma = noise_multiplier * clip_norm / max(n_clients, 1)
    return [u + rng.normal(0, sigma, size=u.shape) for u in update]


def dp_update(update, clip_norm=1.0, noise_multiplier=1.0, n_clients=8, rng=None):
    return add_dp_noise(clip_update(update, clip_norm), clip_norm,
                        noise_multiplier, n_clients, rng)


def secure_aggregate(updates, weights, rng=None):
    """Pairwise-masking secure aggregation.

    For every pair (i, j), a random mask m_ij is added by i and subtracted
    by j. The server receives only masked updates; their weighted sum equals
    the true weighted sum because all masks cancel, while each individual
    masked update reveals nothing about the real update.
    Returns (weighted_average_update, masked_updates)."""
    rng = rng or np.random.default_rng()
    k = len(updates)
    flat = [flatten(u) * w for u, w in zip(updates, weights)]
    masked = [f.copy() for f in flat]
    for i in range(k):
        for j in range(i + 1, k):
            mask = rng.normal(0, 1.0, size=flat[0].shape)
            masked[i] += mask
            masked[j] -= mask
    total = sum(masked) / sum(weights)
    return unflatten(total, updates[0]), masked
