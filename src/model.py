"""Models implemented in pure NumPy: Logistic Regression and an MLP
(multi-layer perceptron, one hidden layer). Parameters are a list of arrays
so federated averaging / masking / noise can treat them uniformly."""
import numpy as np

HIDDEN = 16


def init_params(n_features, model_type="mlp", seed=7):
    rng = np.random.default_rng(seed)
    if model_type == "logreg":
        return [rng.normal(0, 0.05, size=(n_features, 1)), np.zeros(1)]
    return [
        rng.normal(0, np.sqrt(2.0 / n_features), size=(n_features, HIDDEN)),
        np.zeros(HIDDEN),
        rng.normal(0, np.sqrt(2.0 / HIDDEN), size=(HIDDEN, 1)),
        np.zeros(1),
    ]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def predict_proba(params, X):
    if len(params) == 2:  # logistic regression
        return _sigmoid(X @ params[0] + params[1]).ravel()
    h = np.tanh(X @ params[0] + params[1])
    return _sigmoid(h @ params[2] + params[3]).ravel()


def _gradients(params, X, y):
    n = len(y)
    if len(params) == 2:
        p = _sigmoid(X @ params[0] + params[1])
        dz = (p - y.reshape(-1, 1)) / n
        return [X.T @ dz, dz.sum(axis=0)]
    h = np.tanh(X @ params[0] + params[1])
    p = _sigmoid(h @ params[2] + params[3])
    dz2 = (p - y.reshape(-1, 1)) / n
    gW2, gb2 = h.T @ dz2, dz2.sum(axis=0)
    dh = (dz2 @ params[2].T) * (1 - h ** 2)
    return [X.T @ dh, dh.sum(axis=0), gW2, gb2]


def train_local(params, X, y, epochs=5, lr=0.05, prox_mu=0.0, global_params=None,
                batch=32, seed=0):
    """Train a copy of params on local data with Adam.
    prox_mu > 0 gives FedProx: adds (mu/2)||w - w_global||^2 to the loss,
    keeping local models from drifting too far on non-IID data."""
    rng = np.random.default_rng(seed)
    params = [p.copy() for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            grads = _gradients(params, X[idx], y[idx])
            # small weight decay for stability
            grads = [g + 1e-4 * p for g, p in zip(grads, params)]
            if prox_mu > 0 and global_params is not None:
                grads = [g + prox_mu * (p - gp)
                         for g, p, gp in zip(grads, params, global_params)]
            t += 1
            for i in range(len(params)):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def delta(new_params, old_params):
    return [a - b for a, b in zip(new_params, old_params)]


def add_delta(params, d):
    return [p + x for p, x in zip(params, d)]


def flatten(params):
    return np.concatenate([p.ravel() for p in params])


def unflatten(vec, template):
    out, pos = [], 0
    for p in template:
        out.append(vec[pos:pos + p.size].reshape(p.shape).copy())
        pos += p.size
    return out


def norm(params):
    return float(np.sqrt(sum(np.sum(p ** 2) for p in params)))
