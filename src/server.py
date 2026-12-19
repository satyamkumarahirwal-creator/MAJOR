"""Central aggregation server: FedAvg / FedProx / FedAvg+DP with
secure aggregation. The server never receives patient data."""
import numpy as np
from .model import add_delta
from .privacy import dp_update, secure_aggregate


def fedavg_aggregate(updates, weights):
    total_w = float(sum(weights))
    avg = [sum(u[i] * w for u, w in zip(updates, weights)) / total_w
           for i in range(len(updates[0]))]
    return avg


def run_federated(clients, init_params, rounds=15, local_epochs=5, lr=0.05,
                  prox_mu=0.0, dp_noise=None, clip_norm=1.0, secure=True,
                  seed=0, evaluate_fn=None):
    """Run federated rounds. dp_noise=None -> no DP; otherwise the noise
    multiplier. Returns (global_params, history_of_metrics_per_round)."""
    rng = np.random.default_rng(seed)
    global_params = [p.copy() for p in init_params]
    history = []
    for r in range(rounds):
        results = [c.train(global_params, epochs=local_epochs, lr=lr,
                           prox_mu=prox_mu, seed=seed * 100 + r * 10 + i)
                   for i, c in enumerate(clients)]
        updates = [res["update"] for res in results]
        weights = [res["n"] for res in results]
        if dp_noise is not None:
            updates = [dp_update(u, clip_norm, dp_noise, len(clients), rng)
                       for u in updates]
        if secure:
            avg_update, _masked = secure_aggregate(updates, weights, rng)
        else:
            avg_update = fedavg_aggregate(updates, weights)
        global_params = add_delta(global_params, avg_update)
        if evaluate_fn is not None:
            history.append(evaluate_fn(global_params))
    return global_params, history
