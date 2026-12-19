# Federated Learning for Healthcare Privacy — Major Project

**Major Project** — B.Tech Computer Science and Engineering
NRI Institute of Information Science & Technology, Bhopal
Submitted to Rajiv Gandhi Proudyogiki Vishwavidyalaya, Bhopal (M.P.)

**Team** *(carried over from the minor project — to be confirmed)*
- Satyam Kumar Ahirwar (0115CS231101)
- Prashant Rahi (0115CS231072)
- Rohit Oad (0115CS231090)
- Prathvi Bhawsar (0115CS231073)

**Guide:** Ms. Kavita Varma *(carried over from the minor project — to be confirmed)*

## Idea
Eight hospitals train shared **Diabetes** and **Heart Disease** prediction models
**without sharing patient data**. Each hospital trains an MLP neural network on its
own records and sends only a masked model update; the server combines updates using
**FedAvg / FedProx**, protected by **secure aggregation** (pairwise masking) and
optional **differential privacy** noise. A gradient-inversion attack demo shows why
raw updates must never be shared, and how DP noise defeats the attack.

## What is bigger than the minor project
| Aspect | Minor | Major |
|---|---|---|
| Diseases | 1 (diabetes-like) | 2 (Diabetes + Heart Disease) |
| Hospitals | 4 | 8 (non-IID sizes/mixes/rates) |
| Model | Logistic regression | MLP neural network (+ LogReg baseline) |
| Algorithms | Local/Central/FedAvg/DP | + FedProx |
| Secure aggregation | No | Yes (pairwise masking) |
| Privacy attack demo | No | Gradient inversion, measured |
| Web app | Static dashboard | Multi-page app + live prediction forms |
| Graphs | 2 | Accuracy curves, comparison, privacy-utility |

## How to run
```bash
pip install -r requirements.txt
python main.py        # trains everything (~10 s), saves results/
python app.py         # web app at http://localhost:8000
python tests/test_project.py
```
Only `numpy` and `matplotlib` are required. The web app uses Python's stdlib
`http.server` (no Flask).

## Measured results (common held-out test set, 900 patients per disease)
### Diabetes
| Approach | Accuracy | Precision | Recall | F1 | AUC | Privacy |
|---|---|---|---|---|---|---|
| Local-only | 77.26% | 0.607 | 0.535 | 0.564 | 0.810 | High |
| Centralized | 79.33% | 0.648 | 0.554 | 0.597 | 0.829 | None (data pooled) |
| FedAvg | 80.33% | 0.649 | 0.631 | 0.640 | 0.831 | High |
| FedProx | 81.11% | 0.660 | 0.655 | 0.657 | 0.847 | High |
| FedAvg + DP | 81.11% | 0.674 | 0.615 | 0.643 | 0.843 | Very High |
| FedAvg (LogReg) | 81.22% | 0.692 | 0.578 | 0.630 | 0.850 | High |

### Heart Disease
| Approach | Accuracy | Precision | Recall | F1 | AUC | Privacy |
|---|---|---|---|---|---|---|
| Local-only | 75.40% | 0.609 | 0.598 | 0.596 | 0.806 | High |
| Centralized | 78.89% | 0.665 | 0.632 | 0.648 | 0.839 | None (data pooled) |
| FedAvg | 78.67% | 0.664 | 0.621 | 0.642 | 0.842 | High |
| FedProx | 80.22% | 0.707 | 0.610 | 0.655 | 0.852 | High |
| FedAvg + DP | 79.78% | 0.677 | 0.657 | 0.667 | 0.852 | Very High |
| FedAvg (LogReg) | 81.22% | 0.746 | 0.592 | 0.660 | 0.859 | High |

**Conclusion:** Federated models match/beat centralized accuracy while **zero patient
records leave any hospital**. FedProx helps most on non-IID hospital data, and DP
noise costs almost no accuracy while defeating update-inversion attacks
(reconstruction error 0.0 → 2.13, cosine similarity 1.0 → 0.68 as noise increases).

## Project structure
```
main.py            Training pipeline: all algorithms, graphs, saved global models
app.py             Web app: dashboard, live prediction, hospitals, privacy pages
src/data.py        Synthetic data (2 diseases, 8 non-IID hospitals) + scaling
src/model.py       MLP + Logistic Regression (NumPy, Adam, FedProx proximal term)
src/hospital.py    Hospital client (patient data never leaves)
src/server.py      FedAvg/FedProx/DP federated rounds with secure aggregation
src/privacy.py     DP clipping+noise, secure aggregation pairwise masking
src/attack.py      Gradient-inversion privacy attack demo
src/evaluate.py    Accuracy / precision / recall / F1 / AUC
src/predict.py     Load saved global model, predict patient risk
tests/             7 correctness + privacy tests
results/           results.json, graphs, global_models.npz (generated)
```

## Notes / limitations
- Data is **synthetic** with realistic feature sets (Pima Diabetes / UCI Heart
  Disease style) so the project runs anywhere without real patient records.
  To use real data, replace `make_hospital_data()` in `src/data.py` with
  per-hospital CSV loading; the rest of the system is unchanged.
- DP and secure aggregation are faithful simulations of the real mechanisms;
  a production deployment would add formal privacy accounting (epsilon),
  key exchange for masks, and dropout handling.
- Predictions are a student-project demo, **not medical advice**.
