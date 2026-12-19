"""Hospital client. Patient data (X, y) never leaves this object:
train() returns ONLY the model update (delta) and the sample count."""
from .model import train_local, delta


class HospitalClient:
    def __init__(self, name, X, y):
        self.name = name
        self._X = X          # private patient data
        self._y = y          # private labels
        self.n = len(y)

    def train(self, global_params, epochs=5, lr=0.05, prox_mu=0.0, seed=0):
        local = train_local(global_params, self._X, self._y, epochs=epochs,
                            lr=lr, prox_mu=prox_mu,
                            global_params=global_params, seed=seed)
        # Only the update + count leave the hospital. No patient data.
        return {"hospital": self.name, "update": delta(local, global_params),
                "n": self.n, "local_params": local}
