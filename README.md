# AstroExplain — Stellar Classification XAI + Scientific RAG + Local LLM

An end-to-end **local-first** astrophysics intelligence platform that connects **Machine Learning & Deep Learning object classification (`GALAXY`, `STAR`, `QSO`)** with **Explainable AI (SHAP, Integrated Gradients, SOM)**, **Scientific Text Mining (TF-IDF & NMF)**, **Hybrid RAG over 80,184 arXiv astrophysics papers**, and a **local quantized LLM (`Qwen2.5-1.5B-Instruct`)** inside an interactive FastAPI dashboard.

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
        │   Converts top influential features into a scientific query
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

## Key Features

- **6 Trained ML & DL Models:** Random Forest (`rf`), Decision Tree (`dt`), Logistic Regression (`lr`), Naive Bayes (`nb`), PyTorch MLP (`mlp`), and Self-Organizing Map (`som`).
- **Multi-Angle Explainable AI (XAI):**
  - Feature attributions (`SHAP` for tree/linear/NB models, `Integrated Gradients` for MLP, `BMU` map for SOM)
  - Runner-up comparison, astronomical sanity checks, What-If sensitivity curves, and Counterfactual analysis
- **Scientific Text Mining (`80,184` arXiv Papers):**
  - LaTeX cleaning and sentence-aware chunking (`262,448` chunks)
  - Class-specific `TF-IDF` terms (`Galaxy`, `Star`, `Quasar / AGN`) and `8` discovered `NMF` research topics
- **Two-Stage Hybrid RAG (`src/research_retrieval.py`):**
  - Fast TF-IDF candidate retrieval (`top 80` chunks) + dense semantic reranking (`BAAI/bge-small-en-v1.5`)
- **Local LLM Assistant (`src/llm_explainer.py`):**
  - Runs `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` locally via `llama-cpp-python` (thread-safe for FastAPI)
  - Explains predictions using both XAI evidence and retrieved arXiv papers (clearly distinguishing model evidence from literature context)
  - Interactive multi-turn **Astro AI Chat** (`POST /ask-llm`)

---

## Project Structure

```text
llm/
├── data/
│   ├── raw/                          # Place star_classification.csv & astroexplain_research_corpus.csv here
│   ├── processed/
│   │   └── tfidf_topic_summary.json  # Saved TF-IDF & NMF topic mining summary
│   └── cache/                        # Auto-generated TF-IDF retrieval cache
├── models/
│   └── llm/                          # Place GGUF model (e.g. Qwen2.5-1.5B-Instruct-Q4_K_M.gguf) here
├── notebooks/
│   ├── 01_arxiv_corpus_kaggle.ipynb           # Step 1: arXiv corpus filtering (Kaggle)
│   ├── 02_scientific_text_preprocessing.ipynb # Step 2: LaTeX cleaning & chunking
│   ├── 03_scientific_text_mining.ipynb        # Step 3: TF-IDF & NMF topic modeling
│   └── 04_stellar_ml_training.ipynb           # Step 4: ML & DL model training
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

2. **Add datasets & models locally:**
   - Place `star_classification.csv` and `astroexplain_research_corpus.csv` in `data/raw/` (or run `notebooks/02_scientific_text_preprocessing.ipynb` to generate `data/processed/astroexplain_chunks.csv`).
   - Run `notebooks/04_stellar_ml_training.ipynb` (or `steller22/stellar-dashboard/train_missing_models.py`) to populate `steller22/stellar-dashboard/saved_models/`.
   - Download `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` into `models/llm/` (or update `LLM_MODEL_PATH` in `src/config.py`).

3. **Run the dashboard:**
   - Double-click `run.bat` (Windows), or run manually:
     ```bash
     set PYTHONPATH=.
     cd steller22/stellar-dashboard
     python -m uvicorn app:app --host 127.0.0.1 --port 8000
     ```
   - Open `http://127.0.0.1:8000` in your browser.

4. **Test individual modules:**
   ```bash
   python -m src.research_retrieval
   python -m src.xai_research_bridge
   python -m src.llm_explainer
   ```
