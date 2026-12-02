<div align="center">

# STELLER — Astrophysics Classification, XAI, Hybrid RAG & Local LLM

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MLP%20%7C%20LSTM%20%7C%20GRU%20%7C%20SOM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RF%20%7C%20DT%20%7C%20LR%20%7C%20NB-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Interactive%20Dashboard-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20%7C%20Integrated%20Gradients-7B61FF)](#key-features)
[![RAG](https://img.shields.io/badge/RAG-80K%2B%20arXiv%20Papers-0A66C2)](#system-architecture)
[![Local LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B%20GGUF-10B981)](#key-features)

**An end-to-end, local-first astrophysics intelligence platform** combining **8 ML/DL/SOM classifiers** (`GALAXY`, `QSO`, `STAR`) with **Explainable AI**, **Scientific Text Mining (`80,184` arXiv papers)**, **Two-Stage Hybrid RAG**, and a **local quantized LLM (`Qwen2.5-1.5B-Instruct`)** inside a live FastAPI dashboard.

</div>

---

## Team & Contributors

This project was built collaboratively by:
- **Kareem** ([@kareem56](https://github.com/kareem56))
- **Jana Muhammad** ([@jana-ds-da](https://github.com/jana-ds-da))

---

## Interactive Dashboard Preview

<div align="center">
  <img src="docs/assets/ui_overview.jpg" alt="STELLAR Dashboard - Model Selection, SDSS Measurements & Prediction" width="95%"/>
  <br/>
  <sub><i><b>Classification & Confidence:</b> Live switching across 6 ML/DL/SOM models with interactive SDSS sliders and sample presets.</i></sub>
  <br/><br/>
  <img src="docs/assets/ui_xai.jpg" alt="STELLAR XAI - SHAP, Runner-Up Comparison, What-If Curve & Counterfactuals" width="95%"/>
  <br/>
  <sub><i><b>Explainable AI (XAI):</b> Feature contributions (SHAP / Integrated Gradients), runner-up comparison, sanity checks, What-If curves, and counterfactuals.</i></sub>
  <br/><br/>
  <img src="docs/assets/ui_rag_llm_dark.jpg" alt="STELLAR Dark Mode - Redshift Plane, arXiv Hybrid RAG & Local Qwen2.5 Chat" width="95%"/>
  <br/>
  <sub><i><b>Scientific RAG & Local LLM (Dark Mode):</b> Redshift–colour plane, top retrieved arXiv papers with semantic similarity scores, and Qwen2.5-1.5B chat.</i></sub>
</div>

---

## System Architecture

```text
SDSS Measurements (α, δ, u, g, r, i, z, redshift)
        │
        ▼
ML / DL Classifiers (RF, DT, LR, NB, MLP, SOM)  ──►  Predicted Class (GALAXY / QSO / STAR)
        │
        ▼
XAI Attributions (SHAP / Integrated Gradients / SOM BMU)
        │
        ▼
XAI-to-Research Bridge (src/xai_research_bridge.py)
        │   Translates top influential features into a scientific query
        ▼
Two-Stage Hybrid RAG (src/research_retrieval.py)
  ├─ Stage 1: TF-IDF lexical filtering across 262,448 arXiv chunks
  └─ Stage 2: Semantic reranking via fastembed (BAAI/bge-small-en-v1.5)
        │
        ▼
Local LLM Explainer & Chat (src/llm_explainer.py · Qwen2.5-1.5B-Instruct GGUF)
        │   Synthesizes XAI evidence + retrieved arXiv excerpts (no hallucinated claims)
        ▼
Interactive Web Dashboard (steller22/stellar-dashboard)
```

---

## Model Benchmark Results (Test Set: 15,000 SDSS Objects)

All 8 models were evaluated on the same independent **15,000-sample test set** using **Macro-averaged** Precision, Recall, and F1-Score (`average='macro'`):

| Model | Type | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | Classical ML | **97.95%** | **97.69%** | **97.55%** | **97.62%** |
| **GRU (PyTorch)** | Deep Learning (RNN) | 97.21% | 96.92% | 96.70% | 96.79% |
| **Decision Tree** | Classical ML | 97.17% | 96.36% | 97.22% | 96.77% |
| **ANN / MLP (PyTorch)** | Deep Learning | 97.13% | 96.60% | 96.90% | 96.74% |
| **LSTM (PyTorch)** | Deep Learning (RNN) | 96.93% | 96.85% | 96.18% | 96.47% |
| **Logistic Regression** | Classical ML | 95.53% | 94.19% | 95.79% | 94.96% |
| **SOM (PyTorch)** | Unsupervised + Label Mapping | 93.25% | 91.49% | 94.26% | 92.68% |
| **Naive Bayes** | Classical ML | 92.34% | 90.42% | 92.78% | 91.48% |

> **Deployed in Dashboard:** `Random Forest`, `Decision Tree`, `Logistic Regression`, `Naive Bayes`, `PyTorch MLP`, and `PyTorch SOM` (`LSTM` and `GRU` are benchmarked in `notebooks/04_stellar_ml_training.ipynb`).

<div align="center">
  <img src="docs/assets/model_comparison.png" alt="8-Model Comparison Chart" width="90%"/>
  <br/>
  <sub><i>Test-set comparison across all 8 ML, Deep Learning, and Unsupervised SOM models.</i></sub>
</div>

---

## Unsupervised Self-Organizing Map (SOM)

The `10×10` PyTorch SOM was trained **purely unsupervised** on `[redshift, g - r]` without labels, then evaluated via post-training majority-vote label mapping on each neuron (**93.25%** test accuracy):

<div align="center">
  <img src="docs/assets/som_maps.png" alt="SOM U-Matrix, Hit Map, and Class Map" width="95%"/>
  <br/>
  <sub><i>SOM U-Matrix (cluster boundaries), Hit Map (object density), and Class Map (topology preservation).</i></sub>
</div>

---

## Scientific Text Mining (80,184 arXiv Papers)

We filtered and cleaned **80,184** astrophysics papers from arXiv, split them into **262,448** sentence-aware chunks, and applied **TF-IDF (`ngram_range=(1,2)`)** + **NMF Topic Modeling (`8` topics)** to uncover domain-specific terminology:

<div align="center">
  <img src="docs/assets/tfidf_class_terms.png" alt="Class-Specific TF-IDF Terms" width="95%"/>
  <br/>
  <sub><i>Top TF-IDF scientific terms across Galaxy, Star, and Quasar / AGN literature.</i></sub>
</div>

---

## Key Features

- **Multi-Angle Explainable AI (XAI):**
  - `SHAP` (`TreeExplainer` for RF/DT, exact attributions for LR/NB), `Integrated Gradients` for PyTorch MLP, and `BMU` neuron mapping for SOM.
  - Runner-up class comparison, astronomical sanity checks, What-If sensitivity curves, and Counterfactual analysis.
- **Two-Stage Hybrid RAG (`src/research_retrieval.py`):**
  - **Stage 1:** Fast TF-IDF lexical retrieval (`top 80` candidates across `262,448` chunks).
  - **Stage 2:** Semantic reranking with `fastembed` (`BAAI/bge-small-en-v1.5`) returning the top 5 unique arXiv papers with clickable links.
- **Local Quantized LLM (`src/llm_explainer.py`):**
  - Runs **`Qwen2.5-1.5B-Instruct`** (`Q4_K_M` 4-bit GGUF via `llama-cpp-python`, thread-safe for FastAPI).
  - Explains predictions using both XAI evidence and retrieved arXiv papers (clearly distinguishing model evidence from literature context).
  - Includes an interactive multi-turn **Astro AI Chat** (`POST /ask-llm`) directly in the dashboard.

---

## Project Structure

```text
llm/
├── docs/assets/                      # Visualizations & benchmark charts
├── data/
│   ├── raw/                          # Place star_classification.csv & astroexplain_research_corpus.csv here
│   ├── processed/
│   │   └── tfidf_topic_summary.json  # Saved TF-IDF & NMF topic mining summary
│   └── cache/                        # Auto-generated TF-IDF retrieval cache
├── models/
│   └── llm/                          # Place GGUF model (Qwen2.5-1.5B-Instruct-Q4_K_M.gguf) here
├── notebooks/
│   ├── 01_arxiv_corpus_kaggle.ipynb           # Step 1: arXiv corpus filtering (Kaggle)
│   ├── 02_scientific_text_preprocessing.ipynb # Step 2: LaTeX cleaning & chunking
│   ├── 03_scientific_text_mining.ipynb        # Step 3: TF-IDF & NMF topic modeling
│   └── 04_stellar_ml_training.ipynb           # Step 4: 8-Model ML, DL & SOM training
├── src/
│   ├── config.py                     # Centralized paths & model configuration
│   ├── research_retrieval.py         # Two-stage hybrid search (TF-IDF + fastembed)
│   ├── xai_research_bridge.py        # Connects ML + XAI outputs to arXiv retrieval
│   └── llm_explainer.py              # Local Qwen2.5 grounded explainer & chat
├── steller22/
│   └── stellar-dashboard/
│       ├── app.py                    # FastAPI backend (/predict, /explain, /research-explain, /ask-llm, /text-mining)
│       ├── web/index.html            # Interactive glassmorphic dashboard + AI Chat UI
│       ├── class_profile.json        # Per-class feature quantiles
│       └── medians.json              # Imputation medians
├── requirements.txt
├── run.bat                           # One-click Windows launcher
└── README.md
```

---

## Setup & Running Locally

> **Note:** Large model weights (`*.gguf`, `*.pkl`, `*.pth`) and datasets (`*.csv`) are excluded via `.gitignore` to keep the repository lightweight.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare local data & models:**
   - Place `star_classification.csv` and `astroexplain_research_corpus.csv` in `data/raw/` and run `notebooks/02_scientific_text_preprocessing.ipynb` to generate `data/processed/astroexplain_chunks.csv`.
   - Run `notebooks/04_stellar_ml_training.ipynb` (or `steller22/stellar-dashboard/train_missing_models.py`) to populate `steller22/stellar-dashboard/saved_models/`.
   - Download `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` into `models/llm/`.

3. **Launch the dashboard:**
   - Double-click `run.bat` (Windows), or run:
     ```bash
     set PYTHONPATH=.
     cd steller22/stellar-dashboard
     python -m uvicorn app:app --host 127.0.0.1 --port 8000
     ```
   - Open `http://127.0.0.1:8000` in your browser.
