"""
xai_research_bridge.py
Connects ML Prediction + XAI (SHAP) from `steller22/stellar-dashboard` to Scientific Literature Retrieval.
Important: Retrieved papers provide scientific context about the influential features;
they do NOT prove that a specific model prediction is correct.
"""
import os
from src.config import SAVED_MODELS_DIR, STAR_DATA_PATH
from src.research_retrieval import ResearchRetriever

FEATURE_DESCRIPTIONS = {
    "alpha": "right ascension (RA) sky coordinates",
    "delta": "declination (Dec) sky coordinates",
    "ultraviolet": "ultraviolet u-band photometry magnitude",
    "green": "green g-band optical photometry magnitude",
    "red": "red r-band optical photometry magnitude",
    "infrared_1": "near-infrared i-band photometry magnitude",
    "infrared_2": "near-infrared z-band photometry magnitude",
    "redshift": "spectroscopic redshift and cosmological distance",
}

CLASS_QUERY_CONTEXT = {
    "GALAXY": {
        "query_prefix": "galaxy classification SDSS photometry and physical properties",
        "topic_hint": "galaxy_properties",
    },
    "STAR": {
        "query_prefix": "stellar classification stars SDSS photometry and spectral properties",
        "topic_hint": "stellar_properties",
    },
    "QSO": {
        "query_prefix": "quasar QSO active galactic nucleus AGN classification and properties",
        "topic_hint": "quasar_agn_properties",
    },
}


def build_research_query(predicted_class: str, shap_values: dict[str, float], top_n_features: int = 3) -> tuple[str, list[dict]]:
    """Convert predicted class + SHAP feature attributions into a scientific search query."""
    cls_upper = predicted_class.upper()
    ctx = CLASS_QUERY_CONTEXT.get(cls_upper, {"query_prefix": f"{cls_upper} astronomical classification", "topic_hint": None})

    sorted_feats = sorted(shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n_features]
    top_features_info = []
    feat_phrases = []

    for feat, val in sorted_feats:
        desc = FEATURE_DESCRIPTIONS.get(feat, feat)
        direction = "supports prediction (+)" if val >= 0 else "pushes against (-)"
        top_features_info.append({
            "feature": feat,
            "scientific_meaning": desc,
            "shap_value": round(float(val), 4),
            "direction": direction,
        })
        feat_phrases.append(desc)

    query = f"{ctx['query_prefix']} involving {', '.join(feat_phrases)}"
    return query, top_features_info


def explain_with_research(
    predicted_class: str,
    shap_values: dict[str, float],
    retriever: ResearchRetriever,
    top_k: int = 5,
) -> dict:
    """Combine ML Prediction + SHAP attributions with retrieved scientific papers."""
    cls_upper = predicted_class.upper()
    ctx = CLASS_QUERY_CONTEXT.get(cls_upper, {"topic_hint": None})
    query, top_features_info = build_research_query(cls_upper, shap_values)

    papers = retriever.search(query=query, top_k=top_k, topic_hint=ctx.get("topic_hint"))

    return {
        "predicted_class": cls_upper,
        "top_shap_features": top_features_info,
        "generated_query": query,
        "note": (
            "Model evidence (SHAP) explains why the classifier made this prediction; "
            "retrieved papers provide astronomical context about those features and do not prove the prediction."
        ),
        "retrieved_papers": papers,
    }


if __name__ == "__main__":
    import joblib
    import pandas as pd
    import shap

    rf = joblib.load(os.path.join(SAVED_MODELS_DIR, "random_forest.pkl"))
    le = joblib.load(os.path.join(SAVED_MODELS_DIR, "label_encoder.pkl"))
    explainer = shap.TreeExplainer(rf.named_steps["classifier"])

    feats = ["alpha", "delta", "ultraviolet", "green", "red", "infrared_1", "infrared_2", "redshift"]
    df_sdss = pd.read_csv(STAR_DATA_PATH, nrows=50).rename(
        columns={"u": "ultraviolet", "g": "green", "r": "red", "i": "infrared_1", "z": "infrared_2"}
    )

    retriever = ResearchRetriever()
    row_df = df_sdss.iloc[[0]][feats].astype(float)
    pred_cls = str(rf.predict(row_df)[0])
    pred_idx = list(le.classes_).index(pred_cls)

    X_imp = rf.named_steps["imputer"].transform(row_df)
    sv = explainer.shap_values(X_imp)
    class_shap = sv[pred_idx][0] if isinstance(sv, list) else sv[0, :, pred_idx]
    shap_dict = {f: float(v) for f, v in zip(feats, class_shap)}

    result = explain_with_research(pred_cls, shap_dict, retriever, top_k=3)
    print(f"Predicted: {result['predicted_class']} | Query: {result['generated_query']}")
    for p in result["retrieved_papers"]:
        print(f"  - [{p['semantic_score']}] {p['title']}")
