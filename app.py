"""Web app for the Major Project (Python stdlib only, no Flask).

Pages: Dashboard (/) | Predict (/predict) | Hospitals (/hospitals) |
Privacy (/privacy). Binds 0.0.0.0:$PORT for Render.
If results are missing (fresh clone), training runs automatically first.
"""
import html
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "results")

from src.data import DISEASES  # noqa: E402
from src.predict import predict_risk, risk_level  # noqa: E402

TEAM = [("Satyam Kumar Ahirwar", "0115CS231101"),
        ("Prashant Rahi", "0115CS231072"),
        ("Rohit Oad", "0115CS231090"),
        ("Prathvi Bhawsar", "0115CS231073")]
GUIDE = "Ms. Kavita Varma"


def ensure_results():
    if not (os.path.exists(os.path.join(RESULTS, "results.json")) and
            os.path.exists(os.path.join(RESULTS, "global_models.npz"))):
        print("Results not found - running training pipeline first...")
        import main as training
        training.main()


def load_results():
    with open(os.path.join(RESULTS, "results.json")) as f:
        return json.load(f)


CSS = """
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI',system-ui,Arial,sans-serif;
background:#eef4f7;color:#16323f}
header{background:linear-gradient(120deg,#01579b,#00838f);color:#fff;padding:18px 24px}
header h1{margin:0;font-size:24px}header p{margin:4px 0 0;opacity:.92;font-size:14px}
nav{background:#013a5c;padding:0 16px;display:flex;flex-wrap:wrap;gap:4px}
nav a{color:#cfe8f5;text-decoration:none;padding:12px 16px;font-weight:600;font-size:15px}
nav a:hover,nav a.active{background:#00838f;color:#fff;border-radius:6px 6px 0 0}
main{max-width:1150px;margin:24px auto;padding:0 16px 40px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px;margin:18px 0}
.card{background:#fff;border-radius:12px;padding:18px;box-shadow:0 2px 8px rgba(1,60,90,.12);
border-top:4px solid #00838f}
.card .big{font-size:30px;font-weight:700;color:#01579b}
.card .lbl{font-size:13px;color:#5b7a89;text-transform:uppercase;letter-spacing:.5px}
.panel{background:#fff;border-radius:12px;padding:22px;margin:18px 0;
box-shadow:0 2px 8px rgba(1,60,90,.12)}
h2{color:#01579b;margin-top:0}h3{color:#00838f}
table{width:100%;border-collapse:collapse;font-size:14px}
th{background:#01579b;color:#fff;padding:10px;text-align:left}
td{padding:9px 10px;border-bottom:1px solid #dde8ee}
tr:nth-child(even) td{background:#f2f8fb}
tr.best td{background:#e0f2f1;font-weight:700}
img.graph{width:100%;border-radius:8px;border:1px solid #dde8ee}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:800px){.grid2{grid-template-columns:1fr}header h1{font-size:19px}}
label{display:block;font-size:13px;font-weight:600;color:#33586b;margin:10px 0 4px}
input{width:100%;padding:10px;border:1.5px solid #b9d2de;border-radius:8px;font-size:15px}
input:focus{outline:none;border-color:#00838f;box-shadow:0 0 0 3px rgba(0,131,143,.18)}
button{background:linear-gradient(120deg,#01579b,#00838f);color:#fff;border:0;
padding:13px 26px;border-radius:9px;font-size:16px;font-weight:700;cursor:pointer;margin-top:16px}
button:hover{opacity:.92}
.result{border-radius:12px;padding:20px;margin:18px 0;text-align:center}
.result .pct{font-size:44px;font-weight:800}
.low{background:#e8f5e9;color:#1b5e20;border:2px solid #66bb6a}
.medium{background:#fff8e1;color:#e65100;border:2px solid #ffb300}
.high{background:#ffebee;color:#b71c1c;border:2px solid #e53935}
.error{background:#ffebee;border:2px solid #e53935;color:#b71c1c;border-radius:10px;
padding:14px 18px;margin:16px 0;font-weight:600}
.badge{display:inline-block;background:#e0f2f1;color:#00695c;border-radius:20px;
padding:3px 12px;font-size:12px;font-weight:700;margin-right:6px}
footer{text-align:center;color:#5b7a89;font-size:13px;padding:24px}
.small{font-size:13px;color:#5b7a89}
"""


def page(title, active, body):
    links = [("/", "Dashboard"), ("/predict", "Live Prediction"),
             ("/hospitals", "Hospitals"), ("/privacy", "Privacy")]
    nav = "".join(
        f'<a href="{u}" class="{"active" if u == active else ""}">{t}</a>'
        for u, t in links)
    team = ", ".join(f"{n} ({r})" for n, r in TEAM)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} - Federated Learning for Healthcare Privacy</title>
<style>{CSS}</style></head><body>
<header><h1>🏥 Federated Learning for Healthcare Privacy</h1>
<p>Major Project &middot; NRI Institute of Information Science &amp; Technology, Bhopal
&middot; CSE &middot; Submitted to RGPV, Bhopal</p></header>
<nav>{nav}</nav><main>{body}</main>
<footer>Team: {html.escape(team)}<br>Guide: {GUIDE} &middot;
Patient data never leaves any hospital - only model updates are shared.</footer>
</body></html>"""


def pct(x):
    return f"{x * 100:.2f}%"


def dashboard():
    r = load_results()
    meta = r.get("_meta", {})
    cards = ""
    for disease in DISEASES:
        a = r[disease]["algorithms"]
        cards += f"""<div class="card"><div class="lbl">{DISEASES[disease]['label']} - FedAvg accuracy</div>
<div class="big">{pct(a['FedAvg']['accuracy'])}</div>
<div class="small">Centralized {pct(a['Centralized']['accuracy'])} &middot;
Local-only {pct(a['Local-only']['accuracy'])} &middot; FedAvg+DP {pct(a['FedAvg + DP']['accuracy'])}</div></div>"""
    cards += f"""<div class="card"><div class="lbl">Hospitals collaborating</div>
<div class="big">8</div><div class="small">Non-IID data &middot; {meta.get('rounds', 15)} federated rounds &middot;
secure aggregation ON</div></div>
<div class="card"><div class="lbl">Patient data shared</div>
<div class="big">0 records</div><div class="small">Only masked, noise-protected model updates leave each hospital</div></div>"""

    tables = ""
    for disease in DISEASES:
        a = r[disease]["algorithms"]
        best = max(a, key=lambda k: a[k]["accuracy"])
        rows = ""
        privacy = {"Local-only": "High", "Centralized": "None (data pooled)",
                   "FedAvg": "High", "FedProx": "High",
                   "FedAvg + DP": "Very High", "FedAvg (LogReg)": "High"}
        for name, m in a.items():
            cls = ' class="best"' if name == best else ""
            rows += (f"<tr{cls}><td>{name}</td><td>{pct(m['accuracy'])}</td>"
                     f"<td>{m['precision']:.3f}</td><td>{m['recall']:.3f}</td>"
                     f"<td>{m['f1']:.3f}</td><td>{m['auc']:.3f}</td>"
                     f"<td>{privacy.get(name, '')}</td></tr>")
        tables += f"""<div class="panel"><h2>{DISEASES[disease]['label']} - algorithm comparison</h2>
<table><tr><th>Approach</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
<th>F1</th><th>AUC</th><th>Privacy</th></tr>{rows}</table>
<p class="small">Model: MLP neural network (16 hidden units, NumPy), except the
LogReg baseline row. Common held-out test set, 900 patients.</p></div>"""

    body = f"""
<div class="panel"><h2>What this project does</h2>
<p>Eight hospitals train shared <b>Diabetes</b> and <b>Heart Disease</b> prediction
models <b>without sharing patient data</b>. Each hospital trains locally and sends
only a masked model update; the server combines updates with
<b>FedAvg / FedProx</b>, protected by <b>secure aggregation</b> and optional
<b>differential privacy</b> noise.</p>
<span class="badge">8 Hospitals</span><span class="badge">2 Diseases</span>
<span class="badge">MLP Neural Network</span><span class="badge">FedAvg + FedProx</span>
<span class="badge">Differential Privacy</span><span class="badge">Secure Aggregation</span>
<p><a href="/predict"><button>Try Live Prediction &rarr;</button></a></p></div>
<div class="cards">{cards}</div>
{tables}
<div class="panel"><h2>Training progress</h2>
<img class="graph" src="/graphs/accuracy_curves.png" alt="Accuracy curves"></div>
<div class="panel"><h2>Algorithm comparison chart</h2>
<img class="graph" src="/graphs/comparison.png" alt="Comparison chart"></div>
<div class="panel"><h2>Privacy vs accuracy tradeoff</h2>
<img class="graph" src="/graphs/privacy_utility.png" alt="Privacy utility tradeoff">
<p class="small">More DP noise = stronger privacy. Accuracy stays almost stable,
showing privacy protection costs very little utility here.</p></div>"""
    return page("Dashboard", "/", body)


def predict_form(disease, values=None, result_html=""):
    cfg = DISEASES[disease]
    values = values or cfg["defaults"]
    fields = ""
    for i, (feat, unit) in enumerate(zip(cfg["features"], cfg["units"])):
        lo, hi = cfg["ranges"][i]
        fields += f"""<label>{feat} <span class="small">({unit}, range {lo}-{hi})</span></label>
<input name="{feat}" type="number" step="any" value="{values[i]}" required>"""
    return f"""<div class="panel"><h2>{cfg['label']} risk prediction</h2>
<p class="small">Enter patient values (sample values pre-filled). Prediction uses the
federated global model trained by all 8 hospitals.</p>
{result_html}
<form method="post" action="/predict/{disease}">{fields}
<button type="submit">Predict {cfg['label']} Risk</button></form></div>"""


def predict_page(result_html="", disease=None, values=None):
    if disease:
        forms = predict_form(disease, values, result_html)
        other = "heart" if disease == "diabetes" else "diabetes"
        forms += predict_form(other)
    else:
        forms = predict_form("diabetes") + predict_form("heart")
    body = f"""<div class="panel"><h2>Live prediction</h2>
<p>These predictions come from the <b>federated global model</b> - trained across
8 hospitals without any patient data being shared. This is a student project demo
on synthetic data, not medical advice.</p></div>
<div class="grid2">{forms}</div>"""
    return page("Live Prediction", "/predict", body)


def hospitals_page():
    r = load_results()
    sections = ""
    for disease in DISEASES:
        rows = ""
        for h in r[disease]["hospitals"]:
            rows += (f"<tr><td>{html.escape(h['name'])}</td><td>{h['patients']}</td>"
                     f"<td>{h['positive_rate'] * 100:.1f}%</td>"
                     f"<td>{pct(h['local_accuracy'])}</td>"
                     f"<td>{pct(h['federated_accuracy'])}</td></tr>")
        sections += f"""<div class="panel"><h2>{DISEASES[disease]['label']} - hospitals</h2>
<table><tr><th>Hospital</th><th>Patients</th><th>Disease rate</th>
<th>Local model (own data)</th><th>Federated model (own data)</th></tr>{rows}</table>
<p class="small">Hospitals differ in size, patient mix and disease rate (non-IID),
like real hospitals. Small hospitals benefit most from the shared federated model.</p></div>"""
    return page("Hospitals", "/hospitals",
                "<div class='panel'><h2>Participating hospitals</h2>"
                "<p>Each hospital keeps its patient records on its own premises. "
                "Only model updates are sent to the aggregation server.</p></div>"
                + sections)


def privacy_page():
    r = load_results()
    attack_rows = ""
    for disease in DISEASES:
        for a in r[disease]["attack_demo"]:
            attack_rows += (f"<tr><td>{DISEASES[disease]['label']}</td>"
                            f"<td>{a['noise_sigma']}</td>"
                            f"<td>{a['reconstruction_mse']}</td>"
                            f"<td>{a['cosine_similarity']}</td></tr>")
    body = f"""
<div class="panel"><h2>How privacy is protected</h2>
<h3>1. Data never moves</h3>
<p>Patient records stay inside each hospital. Only model updates (numbers describing
what the model learned) are shared - never names, records or raw values.</p>
<h3>2. Secure aggregation (pairwise masking)</h3>
<p>Before sending, every pair of hospitals adds/subtracts a shared random mask to
their updates. The masks cancel out in the total, so the server learns only the
<b>sum of all updates</b> - it cannot see any single hospital's update.</p>
<h3>3. Differential privacy (DP)</h3>
<p>Each update is clipped to a maximum size and Gaussian noise is added. This bounds
how much any single patient can influence the shared model, protecting individuals
even if an attacker analyses the updates.</p></div>
<div class="panel"><h2>Privacy attack demo: gradient inversion</h2>
<p>For a model trained on one patient, the gradient is <b>g = (p - y) x</b>, so an
attacker who sees a raw update can reconstruct the patient's feature vector
<b>x = g / (p - y)</b> exactly. The table shows measured reconstruction quality
(lower error / higher cosine = attacker succeeds) as DP noise increases:</p>
<table><tr><th>Disease</th><th>DP noise (sigma)</th><th>Reconstruction error (MSE)</th>
<th>Cosine similarity to true patient</th></tr>{attack_rows}</table>
<p class="small">With no noise the reconstruction is exact (error 0, cosine 1.0).
With DP noise the reconstruction quickly becomes useless - this is why updates are
never shared raw in this system.</p>
<img class="graph" src="/graphs/privacy_utility.png" alt="Privacy utility tradeoff"></div>"""
    return page("Privacy", "/privacy", body)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, code=200, ctype="text/html; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/":
                self._send(dashboard())
            elif path == "/predict":
                self._send(predict_page())
            elif path == "/hospitals":
                self._send(hospitals_page())
            elif path == "/privacy":
                self._send(privacy_page())
            elif path.startswith("/graphs/"):
                name = os.path.basename(path)
                fpath = os.path.join(RESULTS, name)
                if name.endswith(".png") and os.path.exists(fpath):
                    with open(fpath, "rb") as f:
                        self._send(f.read(), ctype="image/png")
                else:
                    self._send(page("Not found", "", "<div class='panel'>"
                                    "<h2>Graph not found</h2></div>"), 404)
            else:
                self._send(page("Not found", "", "<div class='panel'>"
                                "<h2>Page not found</h2>"
                                "<p><a href='/'>Go to dashboard</a></p></div>"), 404)
        except Exception as e:  # never crash the server on one request
            self._send(page("Error", "", f"<div class='error'>Something went "
                            f"wrong: {html.escape(str(e))}</div>"), 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
            form = parse_qs(self.rfile.read(length).decode())
            disease = path.rsplit("/", 1)[-1]
            if disease not in DISEASES:
                self._send(page("Not found", "", "<div class='panel'>"
                                "<h2>Unknown prediction type</h2></div>"), 404)
                return
            cfg = DISEASES[disease]
            values, errors = [], []
            for i, feat in enumerate(cfg["features"]):
                raw = (form.get(feat) or [""])[0].strip()
                lo, hi = cfg["ranges"][i]
                try:
                    v = float(raw)
                except ValueError:
                    errors.append(f"{feat}: please enter a number.")
                    values.append(cfg["defaults"][i])
                    continue
                if not (lo <= v <= hi):
                    errors.append(f"{feat}: value {v} is outside the valid "
                                  f"range {lo}-{hi}.")
                values.append(v)
            if errors:
                err = ("<div class='error'>Please fix these inputs:<br>"
                       + "<br>".join(html.escape(e) for e in errors) + "</div>")
                self._send(predict_page(err, disease, values))
                return
            prob = predict_risk(disease, values)
            level = risk_level(prob)
            result = f"""<div class="result {level.lower()}">
<div class="lbl">{cfg['label']} risk</div>
<div class="pct">{prob * 100:.1f}%</div>
<div><b>{level} risk</b> according to the federated global model</div>
<div class="small">Demo on synthetic data - not medical advice.</div></div>"""
            self._send(predict_page(result, disease, values))
        except Exception as e:
            self._send(page("Error", "/predict",
                            f"<div class='error'>Prediction failed: "
                            f"{html.escape(str(e))}. Please check your inputs "
                            f"and try again.</div>"), 500)


if __name__ == "__main__":
    ensure_results()
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Serving on http://0.0.0.0:{port}")
    server.serve_forever()
