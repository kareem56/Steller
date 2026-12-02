"""
config.py
Centralized path configuration for the AstroExplain project.
"""
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
CACHE_DIR = os.path.join(DATA_DIR, "cache", "retrieval_cache")

STAR_DATA_PATH = os.path.join(RAW_DATA_DIR, "star_classification.csv")
CORPUS_RAW_PATH = os.path.join(RAW_DATA_DIR, "astroexplain_research_corpus.csv")
CORPUS_CLEAN_PATH = os.path.join(PROCESSED_DATA_DIR, "astroexplain_clean_papers.csv")
CHUNKS_PATH = os.path.join(PROCESSED_DATA_DIR, "astroexplain_chunks.csv")
TOPIC_SUMMARY_PATH = os.path.join(PROCESSED_DATA_DIR, "tfidf_topic_summary.json")

# Models paths
LLM_MODEL_PATH = os.path.join(ROOT_DIR, "models", "llm", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf")
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Existing ML + XAI Dashboard paths
DASHBOARD_DIR = os.path.join(ROOT_DIR, "steller22", "stellar-dashboard")
SAVED_MODELS_DIR = os.path.join(DASHBOARD_DIR, "saved_models")
