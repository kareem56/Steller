"""STELLAR API.  Run:  uvicorn app:app --reload   then open http://127.0.0.1:8000
pip install fastapi uvicorn joblib scikit-learn torch shap pandas numpy
Needs ./saved_models/ from the notebook (random_forest.pkl, mlp_model.pth, mlp_scaler.pkl,
label_encoder.pkl, som_model.pth, som_scaler.pkl, decision_tree.pkl, logistic_regression.pkl,
naive_bayes.pkl) and medians.json (see README note)."""
import json, os, sys, threading
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn, shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
LLM_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if LLM_ROOT not in sys.path:
    sys.path.insert(0, LLM_ROOT)

from src.config import TOPIC_SUMMARY_PATH
from src.research_retrieval import ResearchRetriever
from src.xai_research_bridge import explain_with_research
from src.llm_explainer import LocalLLMExplainer

_retriever = None
_llm_explainer = None
_init_lock = threading.Lock()

def get_retriever():
    global _retriever
    with _init_lock:
        if _retriever is None:
            _retriever = ResearchRetriever()
    return _retriever

def get_llm_explainer():
    global _llm_explainer
    with _init_lock:
        if _llm_explainer is None:
            _llm_explainer = LocalLLMExplainer()
    return _llm_explainer
D = os.path.join(HERE, "saved_models")
FEATS = ["alpha", "delta", "ultraviolet", "green", "red", "infrared_1", "infrared_2", "redshift"]
FIX = ["ultraviolet", "green", "infrared_2"]            # the notebook replaces -9999 in these by the median

class StellarANN(nn.Module):                            # same architecture as the notebook
    def __init__(s, i=8, o=3):
        super().__init__()
        s.network = nn.Sequential(nn.Linear(i, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, o))
    def forward(s, x): return s.network(x)

le = joblib.load(f"{D}/label_encoder.pkl"); CLASSES = list(le.classes_)      # GALAXY, QSO, STAR

# --- Original models ---
rf = joblib.load(f"{D}/random_forest.pkl")
mlp_scaler = joblib.load(f"{D}/mlp_scaler.pkl")
mlp = StellarANN(); mlp.load_state_dict(torch.load(f"{D}/mlp_model.pth", map_location="cpu")); mlp.eval()
som = torch.load(f"{D}/som_model.pth", map_location="cpu", weights_only=False)
som_scaler = joblib.load(f"{D}/som_scaler.pkl")

# --- NEW models: Decision Tree, Logistic Regression, Naive Bayes ---
dt = joblib.load(f"{D}/decision_tree.pkl")
lr = joblib.load(f"{D}/logistic_regression.pkl")
nb = joblib.load(f"{D}/naive_bayes.pkl")

MED = json.load(open(f"{HERE}/medians.json")) if os.path.exists(f"{HERE}/medians.json") else {}
PROFILE = json.load(open(f"{HERE}/class_profile.json")) if os.path.exists(f"{HERE}/class_profile.json") else None   # typical range of each feature per class
rf_expl = shap.TreeExplainer(rf.named_steps["classifier"])
dt_expl = shap.TreeExplainer(dt.named_steps["classifier"])

class Req(BaseModel):
    model: str = "rf"
    features: dict

class SweepReq(Req):
    feature: str
    values: list[float]

def frame(rows):
    df = pd.DataFrame(rows)[FEATS].astype(float)
    for c in FIX:
        bad = df[c] == -9999
        if bad.any():
            if c not in MED: raise HTTPException(422, f"-9999 in {c} but no median in medians.json")
            df.loc[bad, c] = MED[c]
    return df

def som_feats(df):
    x = np.column_stack([df["redshift"], df["green"] - df["red"]])
    x = np.clip(x, np.array(som["clip_low"]), np.array(som["clip_high"]))
    return torch.tensor(som_scaler.transform(x), dtype=torch.float32)

def som_dists(df):                                      # distance of each sample to every neuron
    return torch.cdist(som_feats(df), som["weights"])

ALL_MODELS = ["rf", "mlp", "som", "dt", "lr", "nb"]

def proba(m, df):
    if m == "rf": return rf.predict_proba(df)
    if m == "dt": return dt.predict_proba(df)
    if m == "lr": return lr.predict_proba(df)
    if m == "nb": return nb.predict_proba(df)
    if m == "mlp":
        with torch.no_grad():
            return torch.softmax(mlp(torch.tensor(mlp_scaler.transform(df), dtype=torch.float32)), 1).numpy()
    if m == "som":                                      # heuristic: softmax over the nearest neuron of each class
        d = som_dists(df).numpy(); lab = np.array(som["neuron_label"])
        dc = np.stack([np.where(lab == c, d, 9).min(1) for c in range(len(CLASSES))], 1)
        e = np.exp(-dc / .05); return e / e.sum(1, keepdims=True)
    raise HTTPException(400, f"model must be one of {ALL_MODELS}")

def shap_rf(df):                                        # -> (n_features, n_classes)
    X = rf.named_steps["imputer"].transform(df)
    v = rf_expl.shap_values(X)
    v = np.stack(v, -1) if isinstance(v, list) else v
    return v[0]

def shap_dt(df):                                        # -> (n_features, n_classes)
    X = dt.named_steps["imputer"].transform(df)
    v = dt_expl.shap_values(X)
    v = np.stack(v, -1) if isinstance(v, list) else v
    return v[0]

def shap_lr(df):
    """Exact feature attribution for Logistic Regression: feature value * coefficient."""
    clf = lr.named_steps["classifier"]
    X_scaled = lr.named_steps["scaler"].transform(lr.named_steps["imputer"].transform(df))
    # (X_scaled * coef_) gives shape (3, 8) -> transpose to (8, 3) for (n_features, n_classes)
    return (X_scaled * clf.coef_).T

def shap_nb(df):
    """Exact log-likelihood contribution per feature for Gaussian Naive Bayes relative to other classes."""
    clf = nb.named_steps["classifier"]
    X = nb.named_steps["scaler"].transform(nb.named_steps["imputer"].transform(df))
    theta, var = clf.theta_, clf.var_
    log_p = -0.5 * np.log(2 * np.pi * var) - 0.5 * ((X - theta) ** 2 / var)
    phi = log_p - log_p.mean(axis=0, keepdims=True)
    return phi.T

def ig_mlp(df, steps=64):                               # Integrated Gradients, baseline = mean (0 after scaling)
    x = torch.tensor(mlp_scaler.transform(df), dtype=torch.float32)
    out = np.zeros((x.shape[1], len(CLASSES)))
    for c in range(len(CLASSES)):
        a = torch.linspace(0, 1, steps).view(-1, 1)
        path = (a * x).requires_grad_(True)
        torch.softmax(mlp(path), 1)[:, c].sum().backward()
        out[:, c] = (x[0] * path.grad.mean(0)).detach().numpy()
    return out

app = FastAPI(title="STELLAR API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health(): return {"status": "ok", "classes": CLASSES, "models": ALL_MODELS}

@app.post("/predict")
def predict(r: Req):
    p = proba(r.model, frame([r.features]))[0]
    return {"predicted": CLASSES[int(p.argmax())], "probs": dict(zip(CLASSES, map(float, p)))}

@app.post("/explain")
def explain(r: Req):
    df = frame([r.features]); p = proba(r.model, df)[0]
    out = {"predicted": CLASSES[int(p.argmax())], "probs": dict(zip(CLASSES, map(float, p))), "contrib": [], "som": None, "profile": PROFILE}
    if r.model in ("rf", "mlp", "dt", "lr", "nb"):
        if r.model == "rf":
            phi = shap_rf(df)
        elif r.model == "dt":
            phi = shap_dt(df)
        elif r.model == "mlp":
            phi = ig_mlp(df)
        elif r.model == "lr":
            phi = shap_lr(df)
        else:  # nb
            phi = shap_nb(df)
        out["contrib"] = [{"feature": f, "value": float(df[f].iloc[0]),
                           "phi": dict(zip(CLASSES, map(float, phi[i])))} for i, f in enumerate(FEATS)]
    else:
        d = som_dists(df)[0]; b = int(d.argmin())
        out["som"] = {"rows": som["rows"], "cols": som["cols"], "labels": [int(x) for x in som["neuron_label"]],
                      "bmu": [b // som["cols"], b % som["cols"]], "distance": float(d.min())}
    return out

@app.post("/sweep")
def sweep(r: SweepReq):
    if r.feature not in FEATS: raise HTTPException(400, "unknown feature")
    rows = [{**r.features, r.feature: v} for v in r.values]
    return {"probs": [dict(zip(CLASSES, map(float, p))) for p in proba(r.model, frame(rows))]}


class ResearchReq(BaseModel):
    model: str = "rf"
    features: dict
    use_llm: bool = False
    language: str = "en"
    top_k: int = 5


class AskLLMReq(BaseModel):
    question: str
    predicted_class: str | None = None
    context_info: str | None = None
    history: list[dict] | None = None
    language: str = "en"
    top_k: int = 4


@app.get("/text-mining")
def text_mining():
    if not os.path.exists(TOPIC_SUMMARY_PATH):
        raise HTTPException(404, "tfidf_topic_summary.json not found")
    with open(TOPIC_SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/research-explain")
def research_explain(r: ResearchReq):
    ex = explain(Req(model=r.model, features=r.features))
    pred_cls = ex["predicted"]

    if ex["contrib"]:
        attr_dict = {item["feature"]: float(item["phi"][pred_cls]) for item in ex["contrib"]}
    else:
        # For SOM (uses redshift and green - red), derive feature emphasis from SOM inputs
        df_row = frame([r.features])
        attr_dict = {
            "redshift": float(abs(df_row["redshift"].iloc[0])),
            "green": float(abs(df_row["green"].iloc[0] - df_row["red"].iloc[0])),
            "red": float(abs(df_row["green"].iloc[0] - df_row["red"].iloc[0])) * 0.8,
        }

    bridge_out = explain_with_research(pred_cls, attr_dict, get_retriever(), top_k=r.top_k)
    llm_text = None
    if r.use_llm:
        llm_text = get_llm_explainer().generate_explanation(bridge_out, language=r.language)

    return {
        **bridge_out,
        "model": r.model,
        "probs": ex["probs"],
        "llm_explanation": llm_text,
    }


@app.post("/ask-llm")
def ask_llm(r: AskLLMReq):
    q_clean = r.question.strip().lower()
    casual_greetings = {"hi", "hello", "hey", "thanks", "thank you", "ok", "اهلا", "ازيك", "سلام", "شكرا", "مرحبا"}
    is_casual = q_clean in casual_greetings or (len(q_clean.split()) <= 2 and not any(k in q_clean for k in ("galaxy", "star", "quasar", "qso", "redshift", "shap", "sdss", "agn")))

    papers = []
    if not is_casual:
        topic_hint = None
        if r.predicted_class:
            c = r.predicted_class.upper()
            topic_hint = {
                "GALAXY": "galaxy_properties",
                "STAR": "stellar_properties",
                "QSO": "quasar_agn_properties",
            }.get(c)
        papers = get_retriever().search(r.question, top_k=r.top_k, topic_hint=topic_hint)

    answer = get_llm_explainer().answer_question(
        question=r.question,
        retrieved_papers=papers,
        context_info=r.context_info,
        history=r.history,
        language=r.language,
    )
    return {"question": r.question, "answer": answer, "retrieved_papers": papers}


app.mount("/", StaticFiles(directory=os.path.join(HERE, "web"), html=True), name="web")   # serves the dashboard
