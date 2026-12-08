<div align="center">

# STELLER — Multimodal Astrophysics Classification, XAI, Hybrid RAG & Local LLM

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MLP%20%7C%20LSTM%20%7C%20GRU%20%7C%20SOM%20%7C%20CNN-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RF%20%7C%20DT%20%7C%20LR%20%7C%20NB%20%7C%20KNN%20%7C%20SVM%20%7C%20KMeans-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Interactive%20Dashboard-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20IG%20%7C%20Grad--CAM-7B61FF)](#interactive-dashboard-showcase)
[![RAG](https://img.shields.io/badge/RAG-80K%2B%20arXiv%20Papers-0A66C2)](#system-architecture)
[![Local LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B%20GGUF-10B981)](#system-architecture)

**An end-to-end, local-first multimodal astrophysics intelligence platform** combining **12 ML, Deep Learning, Unsupervised, and Computer Vision models** (`GALAXY`, `QSO`, `STAR`) with **Explainable AI (SHAP, Integrated Gradients, Grad-CAM)**, **Scientific Text Mining (`80,184` arXiv papers)**, **Two-Stage Hybrid RAG**, and a **local quantized LLM (`Qwen2.5-1.5B-Instruct`)** inside an interactive FastAPI dashboard.

</div>

---

## Team & Contributors

This project was built collaboratively by:
- **Kareem** ([@kareem56](https://github.com/kareem56))
- **Jana Muhammad** ([@jana-ds-da](https://github.com/jana-ds-da))

---

## Interactive Dashboard Showcase

<div align="center">
  <img src="docs/assets/ui_models_light.jpg" alt="STELLAR Dashboard - 11 Tabular Models, SDSS Sliders & XAI" width="95%"/>
  <br/>
  <sub><i><b>11 Live Tabular Models & XAI (Light Mode):</b> Instant switching across RF, DT, LR, NB, KNN, SVM, K-Means, MLP, LSTM, GRU, and SOM with confidence ring and SHAP explanations.</i></sub>
  <br/><br/>
  <img src="docs/assets/ui_whatif_som.jpg" alt="What-If Sensitivity Curve, Counterfactuals, Redshift Plane & SOM Grid" width="95%"/>
  <br/>
  <sub><i><b>Deep XAI Diagnostics:</b> What-If probability curves, Counterfactual analysis, Redshift–Colour plane, and 10×10 Unsupervised SOM Winning Neuron map.</i></sub>
  <br/><br/>
  <img src="docs/assets/ui_rag_chat_cnn.jpg" alt="arXiv Hybrid RAG, Qwen2.5 Chat, Text Mining & CNN" width="95%"/>
  <br/>
  <sub><i><b>Scientific RAG, Qwen2.5 Chat & Text Mining:</b> Top retrieved arXiv papers with semantic similarity scores, multi-turn Qwen2.5 AI chat, and TF-IDF / NMF topic explorer.</i></sub>
  <br/><br/>
  <img src="docs/assets/ui_gru_dark.jpg" alt="Dark Mode - PyTorch GRU with Integrated Gradients XAI" width="95%"/>
  <br/>
  <sub><i><b>Dark Mode (PyTorch GRU · 97.21% Test Acc):</b> Integrated Gradients feature attributions and runner-up comparison.</i></sub>
  <br/><br/>
  <img src="docs/assets/ui_cnn_gradcam.jpg" alt="Space Image CNN + Smooth Grad-CAM Visual XAI" width="95%"/>
  <br/>
  <sub><i><b>Space Image Vision (4-Block CNN · 96×96):</b> Real SDSS telescope cutout classification (GALAXY vs STAR) with smooth Grad-CAM heatmap and quantitative morphology XAI.</i></sub>
</div>

---

## System Architecture

```text
 ┌─────────────────────────────────────┐       ┌──────────────────────────────────────┐
 │  Tabular SDSS Photometry + Redshift │       │   SDSS DR17 Telescope Cutout Image   │
 │   (α, δ, u, g, r, i, z, redshift)   │       │            (96 × 96 RGB)             │
 └──────────────────┬──────────────────┘       └──────────────────┬───────────────────┘
                    ▼                                             ▼
      11 Tabular Models (ML/DL/Unsup.)              4-Block PyTorch StellarCNN
    RF · DT · LR · NB · KNN · SVM · KMeans               (GALAXY vs STAR)
          MLP · LSTM · GRU · SOM                                  │
                    │                                             ▼
                    ▼                              Grad-CAM Visual Heatmap +
     XAI Attributions (SHAP / IG / BMU)             Morphology & Color Metrics
                    │                                             │
                    └──────────────────────┬──────────────────────┘
                                           ▼
                      XAI-to-Research Bridge (src/xai_research_bridge.py)
                                           ▼
                      Two-Stage Hybrid RAG (src/research_retrieval.py)
                       ├─ Stage 1: TF-IDF lexical filter (262,448 chunks)
                       └─ Stage 2: Semantic rerank (BAAI/bge-small-en-v1.5)
                                           ▼
                      Local LLM Explainer & Chat (src/llm_explainer.py)
                       └─ Qwen2.5-1.5B-Instruct (4-bit GGUF, thread-safe)
                                           ▼
                      Interactive FastAPI Dashboard (steller22/stellar-dashboard)
```

---

## Complete 12-Model Benchmark Results

### A. Tabular SDSS Classification (Test Set: 15,000 Independent Objects)
All 11 tabular models were evaluated on the exact same stratified **15,000-sample test set** using **Macro-averaged** Precision, Recall, and F1-Score (`average='macro'`):

| Model | Category | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | Classical ML | **97.95%** | **97.69%** | **97.55%** | **97.62%** |
| **GRU (PyTorch)** | Deep Learning (RNN) | 97.21% | 96.92% | 96.70% | 96.79% |
| **Decision Tree** | Classical ML | 97.17% | 96.36% | 97.22% | 96.77% |
| **ANN / MLP (PyTorch)** | Deep Learning | 97.13% | 96.60% | 96.90% | 96.74% |
| **SVM (RBF, C=30)** | Classical ML | 97.12% | 96.90% | 96.56% | 96.70% |
| **LSTM (PyTorch)** | Deep Learning (RNN) | 96.93% | 96.85% | 96.18% | 96.47% |
| **Logistic Regression** | Classical ML | 95.53% | 94.19% | 95.79% | 94.96% |
| **KNN (k=5, distance)** | Classical ML | 93.96% | 93.71% | 92.93% | 93.30% |
| **SOM (PyTorch)** | Unsupervised + Label Mapping | 93.25% | 91.49% | 94.26% | 92.68% |
| **Naive Bayes** | Classical ML | 92.34% | 90.42% | 92.78% | 91.48% |
| **K-Means (k=48)** | Unsupervised + Label Mapping | 85.59% | 85.29% | 82.83% | 83.98% |

<div align="center">
  <img src="docs/assets/all_11_models_benchmark.png" alt="All 11 Tabular Models Benchmark" width="90%"/>
  <br/><br/>
  <img src="docs/assets/models_decision_boundaries.png" alt="Decision Boundaries of All 11 Models on Real SDSS Data" width="96%"/>
  <br/>
  <sub><i><b>How Each Model Sees the Universe:</b> Decision boundaries of all 11 trained models overlaid on real SDSS data in the <code>[redshift, green - red]</code> plane.</i></sub>
</div>

---

## Model Deep Dive & Visualizations

### 1. KNN & Support Vector Machine (SVM)
- **KNN (`k=5, weights='distance'`):** Scaled with `StandardScaler`, tuned across `k = [3, 5, 9, 15, 21]`, achieving **93.96% accuracy**.
- **SVM (RBF Kernel, `C=30.0`):** Tuned on a 15,000-sample stratified subset and fitted with `probability=True` on all 70,000 training objects, reaching **97.12% accuracy**.

<div align="center">
  <img src="docs/assets/knn_tuning.png" alt="KNN Tuning Curve" width="48%"/>
  <img src="docs/assets/svm_confusion_matrix.png" alt="SVM Confusion Matrix" width="48%"/>
</div>

### 2. Unsupervised Learning: SOM & K-Means (with Majority-Vote Label Mapping)
- **SOM (`10×10` PyTorch Grid):** Trained purely unsupervised on `[redshift, green - red]` for 20,000 iterations, achieving **93.25% accuracy** after post-training neuron labeling.
- **K-Means (`k=48`):** Initially scored `77.62%` on all 8 features because sky coordinates (`alpha`, `delta`) act as Euclidean distance noise. By restricting K-Means to the **6 physical photometric + redshift features** with `1st–99th percentile` outlier clipping, accuracy jumped to **85.59%** (`QSO F1 = 0.92`, `GALAXY F1 = 0.89`).

<div align="center">
  <img src="docs/assets/som_maps.png" alt="SOM U-Matrix, Hit Map, and Class Map" width="95%"/>
  <br/><br/>
  <img src="docs/assets/kmeans_clusters.png" alt="K-Means Mapped Clusters and Confusion Matrix" width="90%"/>
</div>

### 3. Space Image Classification: PyTorch `StellarCNN` + Grad-CAM
- **Dataset:** **10,000 real SDSS DR17 JPEG cutouts** (`5,000 GALAXY` + `5,000 STAR`, resized to `96×96` RGB; *note: optical cutouts separate resolved galaxies from point-source stars, whereas separating QSOs from stars requires spectroscopic redshift*).
- **Architecture & Training:** 4 Conv2d+BatchNorm+ReLU blocks (`32 → 64 → 128 → 128`) + `AdaptiveAvgPool2d`, trained with random flips/rotations, `AdamW`, and `CosineAnnealingLR` for 12 epochs → **87.00% Test Accuracy / 87.00% Macro F1** (`1,250` test images).
- **Visual XAI:** Smooth **Grad-CAM** overlays + quantitative core-vs-halo energy, focus footprint, core contrast ratio, and RGB color tone.

<div align="center">
  <img src="docs/assets/cnn_training_curves.png" alt="CNN Training Loss and Validation Macro F1" width="85%"/>
  <br/><br/>
  <img src="docs/assets/cnn_gradcam_grid.png" alt="CNN Grad-CAM Visual XAI on SDSS Test Cutouts" width="90%"/>
</div>

### 4. Scientific Text Mining (`80,184` arXiv Papers)
Cleaned LaTeX expressions from **80,184** astrophysics papers, split them into **262,448** chunks, and extracted domain terminology with **TF-IDF (`ngram_range=(1,2)`)** and **8 NMF topics**:

<div align="center">
  <img src="docs/assets/tfidf_class_terms.png" alt="Class-Specific TF-IDF Terms" width="95%"/>
</div>

---

## Project Structure

```text
llm/
├── docs/assets/                      # UI screenshots & notebook benchmark charts
├── data/
│   ├── raw/                          # star_classification.csv, astroexplain_research_corpus.csv, sdss_images/
│   ├── processed/                    # tfidf_topic_summary.json & cleaned chunks
│   └── cache/                        # Auto-generated TF-IDF retrieval cache
├── models/
│   └── llm/                          # Place GGUF model (Qwen2.5-1.5B-Instruct-Q4_K_M.gguf) here
├── notebooks/
│   ├── 01_arxiv_corpus_kaggle.ipynb           # Step 1: arXiv corpus filtering (Kaggle)
│   ├── 02_scientific_text_preprocessing.ipynb # Step 2: LaTeX cleaning & chunking
│   ├── 03_scientific_text_mining.ipynb        # Step 3: TF-IDF & NMF topic modeling
│   └── 04_stellar_ml_training.ipynb           # Step 4: 12-Model ML, DL, Unsupervised & CNN training
├── src/
│   ├── config.py                     # Centralized paths & model configuration
│   ├── train_new_models.py           # Reproducible training script for LSTM, GRU, KNN, K-Means, SVM, CNN
│   ├── research_retrieval.py         # Two-stage hybrid search (TF-IDF + fastembed)
│   ├── xai_research_bridge.py        # Connects ML + XAI outputs to arXiv retrieval
│   └── llm_explainer.py              # Local Qwen2.5 grounded explainer & chat
├── steller22/
│   └── stellar-dashboard/
│       ├── app.py                    # FastAPI backend (/predict, /explain, /research-explain, /predict-image, /ask-llm, /text-mining)
│       ├── web/index.html            # Interactive Light/Dark dashboard + CNN Vision + AI Chat UI
│       ├── web/samples/              # Sample SDSS cutout images for instant CNN testing
│       ├── class_profile.json        # Per-class feature quantiles
│       └── medians.json              # Imputation medians
├── requirements.txt
├── run.bat                           # One-click Windows launcher
└── README.md
```

---

## Setup & Running Locally

> **Note:** Large model weights (`*.gguf`, `*.pkl`, `*.pth`) and raw datasets (`*.csv`, `sdss_images/`) are excluded via `.gitignore` to keep the repository lightweight.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare local data & models:**
   - Place `star_classification.csv` and `astroexplain_research_corpus.csv` in `data/raw/`, and run `notebooks/02_scientific_text_preprocessing.ipynb`.
   - Train/export models via `notebooks/04_stellar_ml_training.ipynb` (or `python -m src.train_new_models`).
   - Download `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` into `models/llm/`.

3. **Launch the dashboard:**
   - Double-click `run.bat` (Windows), or run:
     ```bash
     set PYTHONPATH=.
     cd steller22/stellar-dashboard
     python -m uvicorn app:app --host 127.0.0.1 --port 8000
     ```
   - Open `http://127.0.0.1:8000` in your browser.
