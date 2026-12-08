"""STELLAR API. Run: uvicorn app:app --reload then open http://127.0.0.1:8000"""
import base64
import io
import json
import os
import sys
import threading

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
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
FIX = ["ultraviolet", "green", "infrared_2"]


class StellarANN(nn.Module):
    def __init__(s, i=8, o=3):
        super().__init__()
        s.network = nn.Sequential(
            nn.Linear(i, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, o),
        )

    def forward(s, x):
        return s.network(x)


class StellarLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, num_classes=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class StellarGRU(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, num_classes=3, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class StellarCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


le = joblib.load(f"{D}/label_encoder.pkl")
CLASSES = list(le.classes_)  # ['GALAXY', 'QSO', 'STAR']

# --- Classical ML models ---
rf = joblib.load(f"{D}/random_forest.pkl")
dt = joblib.load(f"{D}/decision_tree.pkl")
lr = joblib.load(f"{D}/logistic_regression.pkl")
nb = joblib.load(f"{D}/naive_bayes.pkl")
knn = joblib.load(f"{D}/knn_model.pkl")
svm = joblib.load(f"{D}/svm_model.pkl")
kmeans_bundle = joblib.load(f"{D}/kmeans_model.pkl")

# --- Deep Learning & Unsupervised SOM ---
mlp_scaler = joblib.load(f"{D}/mlp_scaler.pkl")
mlp = StellarANN()
mlp.load_state_dict(torch.load(f"{D}/mlp_model.pth", map_location="cpu"))
mlp.eval()

lstm_ckpt = torch.load(f"{D}/lstm_model.pth", map_location="cpu", weights_only=False)
lstm = StellarLSTM(
    input_size=lstm_ckpt["input_size"], hidden_size=lstm_ckpt["hidden_size"],
    num_layers=lstm_ckpt["num_layers"], num_classes=lstm_ckpt["num_classes"], dropout=lstm_ckpt["dropout"],
)
lstm.load_state_dict(lstm_ckpt["state_dict"])
lstm.eval()

gru_ckpt = torch.load(f"{D}/gru_model.pth", map_location="cpu", weights_only=False)
gru = StellarGRU(
    input_size=gru_ckpt["input_size"], hidden_size=gru_ckpt["hidden_size"],
    num_layers=gru_ckpt["num_layers"], num_classes=gru_ckpt["num_classes"], dropout=gru_ckpt["dropout"],
)
gru.load_state_dict(gru_ckpt["state_dict"])
gru.eval()

som = torch.load(f"{D}/som_model.pth", map_location="cpu", weights_only=False)
som_scaler = joblib.load(f"{D}/som_scaler.pkl")

cnn_ckpt = torch.load(f"{D}/cnn_model.pth", map_location="cpu", weights_only=False)
CNN_CLASSES = cnn_ckpt["class_names"]
CNN_IMG_SIZE = cnn_ckpt.get("img_size", 64)
cnn = StellarCNN(num_classes=len(CNN_CLASSES))
cnn.load_state_dict(cnn_ckpt["state_dict"])
cnn.eval()

MED = json.load(open(f"{HERE}/medians.json")) if os.path.exists(f"{HERE}/medians.json") else {}
PROFILE = json.load(open(f"{HERE}/class_profile.json")) if os.path.exists(f"{HERE}/class_profile.json") else None
rf_expl = shap.TreeExplainer(rf.named_steps["classifier"])
dt_expl = shap.TreeExplainer(dt.named_steps["classifier"])

ALL_MODELS = ["rf", "dt", "lr", "nb", "knn", "svm", "kmeans", "mlp", "lstm", "gru", "som"]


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
            if c not in MED:
                raise HTTPException(422, f"-9999 in {c} but no median in medians.json")
            df.loc[bad, c] = MED[c]
    return df


def som_feats(df):
    x = np.column_stack([df["redshift"], df["green"] - df["red"]])
    x = np.clip(x, np.array(som["clip_low"]), np.array(som["clip_high"]))
    return torch.tensor(som_scaler.transform(x), dtype=torch.float32)


def som_dists(df):
    return torch.cdist(som_feats(df), som["weights"])


def kmeans_proba(df):
    km_feats = kmeans_bundle.get("feats", FEATS)
    raw = kmeans_bundle["imputer"].transform(df[km_feats])
    if "clip_low" in kmeans_bundle and "clip_high" in kmeans_bundle:
        raw = np.clip(raw, kmeans_bundle["clip_low"], kmeans_bundle["clip_high"])
    X = kmeans_bundle["scaler"].transform(raw)
    dists = kmeans_bundle["kmeans"].transform(X)  # (N, n_clusters)
    cmap = np.array(kmeans_bundle["cluster_map"])
    dc = np.stack([np.where(cmap == c, dists, 1e9).min(1) for c in range(len(CLASSES))], 1)
    e = np.exp(-dc / 0.5)
    return e / e.sum(1, keepdims=True)


def proba(m, df):
    if m == "rf":
        return rf.predict_proba(df)
    if m == "dt":
        return dt.predict_proba(df)
    if m == "lr":
        return lr.predict_proba(df)
    if m == "nb":
        return nb.predict_proba(df)
    if m == "knn":
        return knn.predict_proba(df)
    if m == "svm":
        return svm.predict_proba(df)
    if m == "kmeans":
        return kmeans_proba(df)
    if m == "mlp":
        with torch.no_grad():
            return torch.softmax(mlp(torch.tensor(mlp_scaler.transform(df), dtype=torch.float32)), 1).numpy()
    if m == "lstm":
        with torch.no_grad():
            x = torch.tensor(mlp_scaler.transform(df), dtype=torch.float32).unsqueeze(-1)
            return torch.softmax(lstm(x), 1).numpy()
    if m == "gru":
        with torch.no_grad():
            x = torch.tensor(mlp_scaler.transform(df), dtype=torch.float32).unsqueeze(-1)
            return torch.softmax(gru(x), 1).numpy()
    if m == "som":
        d = som_dists(df).numpy()
        lab = np.array(som["neuron_label"])
        dc = np.stack([np.where(lab == c, d, 9).min(1) for c in range(len(CLASSES))], 1)
        e = np.exp(-dc / 0.05)
        return e / e.sum(1, keepdims=True)
    raise HTTPException(400, f"model must be one of {ALL_MODELS}")


def shap_rf(df):
    X = rf.named_steps["imputer"].transform(df)
    v = rf_expl.shap_values(X)
    v = np.stack(v, -1) if isinstance(v, list) else v
    return v[0]


def shap_dt(df):
    X = dt.named_steps["imputer"].transform(df)
    v = dt_expl.shap_values(X)
    v = np.stack(v, -1) if isinstance(v, list) else v
    return v[0]


def shap_lr(df):
    clf = lr.named_steps["classifier"]
    X_scaled = lr.named_steps["scaler"].transform(lr.named_steps["imputer"].transform(df))
    return (X_scaled * clf.coef_).T


def shap_nb(df):
    clf = nb.named_steps["classifier"]
    X = nb.named_steps["scaler"].transform(nb.named_steps["imputer"].transform(df))
    theta, var = clf.theta_, clf.var_
    log_p = -0.5 * np.log(2 * np.pi * var) - 0.5 * ((X - theta) ** 2 / var)
    phi = log_p - log_p.mean(axis=0, keepdims=True)
    return phi.T


def ig_mlp(df, steps=64):
    x = torch.tensor(mlp_scaler.transform(df), dtype=torch.float32)
    out = np.zeros((x.shape[1], len(CLASSES)))
    for c in range(len(CLASSES)):
        a = torch.linspace(0, 1, steps).view(-1, 1)
        path = (a * x).requires_grad_(True)
        torch.softmax(mlp(path), 1)[:, c].sum().backward()
        out[:, c] = (x[0] * path.grad.mean(0)).detach().numpy()
    return out


def ig_rnn(rnn_model, df, steps=32):
    """Integrated Gradients attribution for LSTM and GRU."""
    x = torch.tensor(mlp_scaler.transform(df), dtype=torch.float32).unsqueeze(-1)  # (1, 8, 1)
    out = np.zeros((8, len(CLASSES)))
    rnn_model.train()  # CuDNN/PyTorch RNN backward safety
    try:
        for c in range(len(CLASSES)):
            a = torch.linspace(0, 1, steps).view(-1, 1, 1)
            path = (a * x).requires_grad_(True)
            torch.softmax(rnn_model(path), 1)[:, c].sum().backward()
            out[:, c] = (x[0, :, 0] * path.grad.mean(0)[:, 0]).detach().numpy()
    finally:
        rnn_model.eval()
    return out


def perturbation_attr(m, df):
    """Leave-one-feature-at-baseline attribution for KNN, SVM, and K-Means."""
    base_probs = proba(m, df)[0]
    baseline_row = df.iloc[0].copy()
    # Use overall feature medians (or GALAXY/STAR midpoints) as reference baseline
    ref_vals = {
        "alpha": 180.0, "delta": 23.0, "ultraviolet": 22.0, "green": 21.0,
        "red": 20.0, "infrared_1": 19.3, "infrared_2": 18.8, "redshift": 0.45,
    }
    rows = []
    for f in FEATS:
        mod = baseline_row.copy()
        mod[f] = MED.get(f, ref_vals[f])
        rows.append(mod.to_dict())
    mod_probs = proba(m, frame(rows))  # (8, 3)
    return base_probs[None, :] - mod_probs


app = FastAPI(title="STELLAR API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES, "models": ALL_MODELS, "cnn_classes": CNN_CLASSES}


@app.post("/predict")
def predict(r: Req):
    p = proba(r.model, frame([r.features]))[0]
    return {"predicted": CLASSES[int(p.argmax())], "probs": dict(zip(CLASSES, map(float, p)))}


@app.post("/explain")
def explain(r: Req):
    df = frame([r.features])
    p = proba(r.model, df)[0]
    out = {"predicted": CLASSES[int(p.argmax())], "probs": dict(zip(CLASSES, map(float, p))), "contrib": [], "som": None, "profile": PROFILE}
    if r.model != "som":
        if r.model == "rf":
            phi = shap_rf(df)
        elif r.model == "dt":
            phi = shap_dt(df)
        elif r.model == "lr":
            phi = shap_lr(df)
        elif r.model == "nb":
            phi = shap_nb(df)
        elif r.model == "mlp":
            phi = ig_mlp(df)
        elif r.model == "lstm":
            phi = ig_rnn(lstm, df)
        elif r.model == "gru":
            phi = ig_rnn(gru, df)
        else:  # knn, svm, kmeans
            phi = perturbation_attr(r.model, df)
        out["contrib"] = [
            {"feature": f, "value": float(df[f].iloc[0]), "phi": dict(zip(CLASSES, map(float, phi[i])))}
            for i, f in enumerate(FEATS)
        ]
    else:
        d = som_dists(df)[0]
        b = int(d.argmin())
        out["som"] = {
            "rows": som["rows"], "cols": som["cols"], "labels": [int(x) for x in som["neuron_label"]],
            "bmu": [b // som["cols"], b % som["cols"]], "distance": float(d.min()),
        }
    return out


@app.post("/sweep")
def sweep(r: SweepReq):
    if r.feature not in FEATS:
        raise HTTPException(400, "unknown feature")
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


@app.post("/predict-image")
async def predict_image(
    file: UploadFile = File(...),
    use_llm: bool = Form(False),
    language: str = Form("en"),
):
    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")

    resized = pil_img.resize((CNN_IMG_SIZE, CNN_IMG_SIZE))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 64, 64)

    # Forward + Grad-CAM on last conv block (cnn.features[9] = ReLU after Conv2d(32, 64))
    activations = []
    gradients = []

    def fwd_hook(_, __, out):
        activations.append(out)

    def bwd_hook(_, __, grad_out):
        gradients.append(grad_out[0])

    h1 = cnn.features[14].register_forward_hook(fwd_hook)
    h2 = cnn.features[14].register_full_backward_hook(bwd_hook)
    try:
        cnn.zero_grad()
        logits = cnn(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax().item())
        pred_cls = CNN_CLASSES[pred_idx]
        logits[0, pred_idx].backward()

        act = activations[0][0].detach().numpy()   # (128, H', W')
        grad = gradients[0][0].detach().numpy()    # (128, H', W')
        weights = grad.mean(axis=(1, 2))
        cam = np.maximum((weights[:, None, None] * act).sum(axis=0), 0)
        # Suppress 1-pixel Conv2d(padding=1) border artifact
        if cam.shape[0] > 2 and cam.shape[1] > 2:
            cam[0, :] = 0; cam[-1, :] = 0; cam[:, 0] = 0; cam[:, -1] = 0
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((CNN_IMG_SIZE, CNN_IMG_SIZE), Image.BICUBIC).filter(ImageFilter.GaussianBlur(radius=3.5))
        cam_arr = np.clip(np.asarray(cam_img, dtype=np.float32) / 255.0, 0.0, 1.0)

        # Smooth vibrant fire/jet overlay: keep dark space clean where cam < 0.18
        base_rgb = np.asarray(resized, dtype=np.float32)
        alpha_map = np.clip((cam_arr - 0.18) / 0.82, 0.0, 1.0)[..., None] * 0.65
        heat = np.zeros_like(base_rgb)
        heat[..., 0] = np.clip(cam_arr * 2.0, 0, 1) * 255.0            # Red
        heat[..., 1] = np.clip((cam_arr - 0.35) * 1.8, 0, 1) * 255.0   # Orange -> Yellow
        heat[..., 2] = np.clip((cam_arr - 0.75) * 3.0, 0, 1) * 200.0   # White-hot peak
        overlay = np.clip((1.0 - alpha_map) * base_rgb + alpha_map * heat, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(overlay).resize((192, 192), Image.BICUBIC).save(buf, format="PNG")
        gradcam_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        # Quantitative Visual XAI from Grad-CAM & Image Morphology
        H, W = cam_arr.shape
        yy, xx = np.ogrid[:H, :W]
        dist_center = np.sqrt((yy - H / 2.0) ** 2 + (xx - W / 2.0) ** 2)
        core_mask = dist_center <= (0.22 * H)
        outer_mask = (dist_center > (0.22 * H)) & (dist_center <= (0.45 * H))

        total_cam = float(cam_arr.sum()) + 1e-8
        core_energy_pct = float(cam_arr[core_mask].sum() / total_cam * 100.0)
        halo_energy_pct = float(cam_arr[outer_mask].sum() / total_cam * 100.0)
        focus_area_pct = float((cam_arr >= 0.5).mean() * 100.0)

        lum = base_rgb.mean(axis=2)  # brightness map
        core_lum = float(lum[core_mask].mean())
        bg_lum = float(lum[~core_mask].mean()) + 1e-5
        contrast_ratio = core_lum / bg_lum

        conf_pct = float(probs[pred_idx].item() * 100.0)
        is_core_dominant = core_energy_pct >= halo_energy_pct
        is_compact = focus_area_pct < 18.0

        # Measure dominant color tone of the object
        obj_rgb = base_rgb[core_mask].mean(axis=0)  # R, G, B
        color_tone = "warm/reddish" if obj_rgb[0] > obj_rgb[2] * 1.15 else ("blue-white" if obj_rgb[2] > obj_rgb[0] * 1.1 else "balanced white")

        xai_details = [
            {
                "ok": True,
                "text": f"<b>Attention Split (Core vs Halo):</b> {core_energy_pct:.1f}% of Grad-CAM energy is in the central core vs {halo_energy_pct:.1f}% in the outer halo."
            },
            {
                "ok": (pred_cls == "STAR" and is_compact) or (pred_cls == "GALAXY" and not is_compact),
                "text": f"<b>Focus Footprint:</b> {focus_area_pct:.1f}% of pixels have high activation (&ge;50%) — {'compact footprint' if is_compact else 'broad spatial footprint'}."
            },
            {
                "ok": contrast_ratio > 1.2,
                "text": f"<b>Core Contrast &amp; Color:</b> Center is <b>{contrast_ratio:.2f}x</b> brighter than background, with a <b>{color_tone}</b> optical profile (R={obj_rgb[0]:.0f}, G={obj_rgb[1]:.0f}, B={obj_rgb[2]:.0f})."
            },
            {
                "ok": conf_pct >= 75.0,
                "text": (
                    f"<b>Decision Summary ({conf_pct:.1f}% confidence):</b> CNN predicts <b>{pred_cls}</b> based on "
                    + ("a concentrated central peak." if is_core_dominant else "extended outer halo/surrounding structure.")
                )
            },
        ]
    finally:
        h1.remove()
        h2.remove()

    # Connect CNN prediction to arXiv Hybrid RAG
    if pred_cls == "GALAXY":
        query = "galaxy morphology SDSS optical imaging extended source classification"
        topic_hint = "galaxy_properties"
    else:
        query = "stellar point source PSF SDSS optical imaging star classification"
        topic_hint = "stellar_properties"

    papers = get_retriever().search(query, top_k=4, topic_hint=topic_hint)
    llm_text = None
    if use_llm:
        bridge_like = {
            "predicted_class": pred_cls,
            "top_shap_features": [
                {
                    "feature": "CNN Visual Morphology (Grad-CAM)",
                    "scientific_meaning": "spatial light distribution & radial profile in SDSS cutout image",
                    "shap_value": round(float(probs[pred_idx].item()), 4),
                    "direction": "supports prediction (+)",
                }
            ],
            "retrieved_papers": papers,
        }
        llm_text = get_llm_explainer().generate_explanation(bridge_like, language=language)

    return {
        "predicted": pred_cls,
        "probs": {c: float(probs[i].item()) for i, c in enumerate(CNN_CLASSES)},
        "gradcam_image": gradcam_b64,
        "xai_details": xai_details,
        "generated_query": query,
        "retrieved_papers": papers,
        "llm_explanation": llm_text,
    }


@app.post("/ask-llm")
def ask_llm(r: AskLLMReq):
    q_clean = r.question.strip().lower()
    casual_greetings = {"hi", "hello", "hey", "thanks", "thank you", "ok", "اهلا", "ازيك", "سلام", "شكرا", "مرحبا"}
    is_casual = q_clean in casual_greetings or (
        len(q_clean.split()) <= 2
        and not any(k in q_clean for k in ("galaxy", "star", "quasar", "qso", "redshift", "shap", "sdss", "agn", "cnn"))
    )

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


app.mount("/", StaticFiles(directory=os.path.join(HERE, "web"), html=True), name="web")
