"""Major Project: Federated Learning for Healthcare Privacy (expanded).

Trains and compares, for TWO diseases (Diabetes + Heart Disease) across
8 non-IID hospitals:
  Local-only | Centralized | FedAvg | FedProx | FedAvg + Differential Privacy
with an MLP (neural network) model, plus a Logistic Regression FedAvg
baseline. Secure aggregation (pairwise masking) is used in all federated
runs. Also runs a gradient-inversion privacy attack demo and a
privacy-utility tradeoff sweep.

Outputs (results/): results.json, graphs (PNG), global_models.npz
Run:  python main.py     then     python app.py
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import DISEASES, make_hospital_data, scale
from src.model import init_params, train_local
from src.hospital import HospitalClient
from src.server import run_federated
from src.evaluate import metrics
from src.attack import inversion_demo

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROUNDS = 15
LOCAL_EPOCHS = 3
LR = 0.05
CLIP = 1.0
DP_NOISE = 1.0
PROX_MU = 0.1


def run_disease(disease):
    print(f"\n=== {DISEASES[disease]['label']} ===")
    hospitals, X_test_raw, y_test = make_hospital_data(disease)
    X_test = scale(disease, X_test_raw)
    clients = [HospitalClient(h["name"], scale(disease, h["X"]), h["y"])
               for h in hospitals]
    n_features = len(DISEASES[disease]["features"])
    init = init_params(n_features, "mlp", seed=7)
    ev = lambda p: metrics(p, X_test, y_test)  # noqa: E731
    out = {"hospitals": [], "algorithms": {}, "curves": {}}

    for h, c in zip(hospitals, clients):
        out["hospitals"].append({
            "name": h["name"], "patients": int(c.n),
            "positive_rate": round(float(h["y"].mean()), 3)})

    # 1) Local-only: each hospital alone, average metrics
    local_metrics = []
    for i, c in enumerate(clients):
        res = c.train(init, epochs=LOCAL_EPOCHS * 4, lr=LR, seed=50 + i)
        local_metrics.append(ev(res["local_params"]))
    out["algorithms"]["Local-only"] = {
        k: round(float(np.mean([m[k] for m in local_metrics])), 4)
        for k in local_metrics[0]}
    print("Local-only      ", out["algorithms"]["Local-only"])

    # 2) Centralized: all data pooled (privacy NOT preserved; reference only)
    X_all = np.vstack([scale(disease, h["X"]) for h in hospitals])
    y_all = np.concatenate([h["y"] for h in hospitals])
    central = train_local(init, X_all, y_all,
                          epochs=ROUNDS * LOCAL_EPOCHS // 2, lr=LR, seed=1)
    out["algorithms"]["Centralized"] = ev(central)
    print("Centralized     ", out["algorithms"]["Centralized"])

    # 3-5) Federated variants (secure aggregation ON)
    fedavg_params = None
    for name, kwargs in [
        ("FedAvg", {}),
        ("FedProx", {"prox_mu": PROX_MU}),
        ("FedAvg + DP", {"dp_noise": DP_NOISE, "clip_norm": CLIP}),
    ]:
        params, history = run_federated(
            clients, init, rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, lr=LR,
            secure=True, seed=11, evaluate_fn=ev, **kwargs)
        out["algorithms"][name] = ev(params)
        out["curves"][name] = [h["accuracy"] for h in history]
        print(f"{name:16s}", out["algorithms"][name])
        if name == "FedAvg":
            fedavg_params = params

    # Logistic Regression FedAvg baseline (model comparison)
    init_lr = init_params(n_features, "logreg", seed=7)
    lr_params, _ = run_federated(clients, init_lr, rounds=ROUNDS,
                                 local_epochs=LOCAL_EPOCHS, lr=LR,
                                 secure=True, seed=11, evaluate_fn=ev)
    out["algorithms"]["FedAvg (LogReg)"] = ev(lr_params)
    print("FedAvg (LogReg) ", out["algorithms"]["FedAvg (LogReg)"])

    # Per-hospital: local vs federated model on own data
    for i, (h, c) in enumerate(zip(hospitals, clients)):
        X_own = scale(disease, h["X"])
        res = c.train(init, epochs=LOCAL_EPOCHS * 4, lr=LR, seed=50 + i)
        out["hospitals"][i]["local_accuracy"] = metrics(
            res["local_params"], X_own, h["y"])["accuracy"]
        out["hospitals"][i]["federated_accuracy"] = metrics(
            fedavg_params, X_own, h["y"])["accuracy"]

    # Privacy-utility tradeoff: DP noise sweep (shorter runs)
    tradeoff = []
    for noise in [0.0, 0.5, 1.0, 2.0, 4.0]:
        kw = {} if noise == 0 else {"dp_noise": noise, "clip_norm": CLIP}
        params, _ = run_federated(clients, init, rounds=10,
                                  local_epochs=LOCAL_EPOCHS, lr=LR,
                                  secure=True, seed=11, **kw)
        tradeoff.append({"noise_multiplier": noise,
                         "accuracy": ev(params)["accuracy"]})
    out["privacy_utility"] = tradeoff
    print("Privacy-utility ", tradeoff)

    # Gradient inversion attack demo (on logreg model: exact math)
    out["attack_demo"] = inversion_demo(lr_params, X_test, y_test)
    print("Attack demo     ", out["attack_demo"])
    return out, fedavg_params


def make_graphs(results):
    os.makedirs(RESULTS, exist_ok=True)
    # Accuracy curves per disease
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, disease in zip(axes, results):
        for name, curve in results[disease]["curves"].items():
            ax.plot(range(1, len(curve) + 1), [c * 100 for c in curve],
                    marker="o", ms=3, label=name)
        ax.set_title(f"{DISEASES[disease]['label']} - accuracy per round")
        ax.set_xlabel("Federated round"); ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "accuracy_curves.png"), dpi=130)
    plt.close(fig)

    # Algorithm comparison per disease
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, disease in zip(axes, results):
        algos = results[disease]["algorithms"]
        names = list(algos)
        vals = [algos[n]["accuracy"] * 100 for n in names]
        colors = ["#90a4ae", "#ef5350", "#00897b", "#3949ab", "#fb8c00", "#8e24aa"]
        ax.bar(range(len(names)), vals, color=colors[:len(names)])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(min(vals) - 4, max(vals) + 2)
        ax.set_title(f"{DISEASES[disease]['label']} - algorithm comparison")
        ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.15, f"{v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "comparison.png"), dpi=130)
    plt.close(fig)

    # Privacy-utility tradeoff
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for disease in results:
        pts = results[disease]["privacy_utility"]
        ax.plot([p["noise_multiplier"] for p in pts],
                [p["accuracy"] * 100 for p in pts], marker="o",
                label=DISEASES[disease]["label"])
    ax.set_xlabel("DP noise multiplier (more noise = more privacy)")
    ax.set_ylabel("FedAvg test accuracy (%)")
    ax.set_title("Privacy-Utility Tradeoff (Differential Privacy)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "privacy_utility.png"), dpi=130)
    plt.close(fig)


def main():
    start = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    results, models = {}, {}
    for disease in DISEASES:
        results[disease], models[disease] = run_disease(disease)
    results["_meta"] = {
        "rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS,
        "hospitals": 8, "model": "MLP (16 hidden units, NumPy)",
        "secure_aggregation": True, "dp_clip_norm": CLIP,
        "dp_noise_multiplier": DP_NOISE, "fedprox_mu": PROX_MU,
        "data": "Synthetic (realistic feature sets; see src/data.py)",
        "training_seconds": round(time.time() - start, 1),
    }
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    save = {}
    for disease, params in models.items():
        for i, p in enumerate(params):
            save[f"{disease}_w{i}"] = p
    np.savez(os.path.join(RESULTS, "global_models.npz"), **save)
    make_graphs({d: results[d] for d in DISEASES})
    print(f"\nDone in {time.time() - start:.1f}s. Results in results/")
    print("Now run:  python app.py   and open http://localhost:8000")


if __name__ == "__main__":
    main()
