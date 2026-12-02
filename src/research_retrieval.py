"""
research_retrieval.py
Two-Stage Hybrid Scientific Research Retrieval Module:
  Stage 1: Fast TF-IDF candidate retrieval across 262,448 astronomy paper chunks.
  Stage 2: Semantic reranking using a dense Embedding Model (fastembed BAAI/bge-small-en-v1.5).
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fastembed import TextEmbedding

from src.config import CACHE_DIR, CHUNKS_PATH, DEFAULT_EMBED_MODEL


class ResearchRetriever:
    def __init__(self, chunks_path: str = CHUNKS_PATH, cache_dir: str = CACHE_DIR, embed_model: str = DEFAULT_EMBED_MODEL):
        self.chunks_path = chunks_path
        self.cache_dir = cache_dir
        self.embed_model_name = embed_model
        os.makedirs(self.cache_dir, exist_ok=True)

        self.df_chunks = None
        self.vectorizer = None
        self.tfidf_matrix = None
        self.embedder = None

        self._load_or_build_index()

    def _load_or_build_index(self):
        vec_path = os.path.join(self.cache_dir, "tfidf_vectorizer.pkl")
        mat_path = os.path.join(self.cache_dir, "tfidf_matrix.pkl")
        df_path = os.path.join(self.cache_dir, "chunks_meta.pkl")

        if os.path.exists(vec_path) and os.path.exists(mat_path) and os.path.exists(df_path):
            self.df_chunks = pd.read_pickle(df_path)
            with open(vec_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(mat_path, "rb") as f:
                self.tfidf_matrix = pickle.load(f)
        else:
            print("Building TF-IDF chunk index (first-time setup)...")
            self.df_chunks = pd.read_csv(self.chunks_path, dtype={"paper_id": "string", "chunk_id": "string"}, low_memory=False)
            self.df_chunks["chunk_text"] = self.df_chunks["chunk_text"].fillna("")
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=25000,
                min_df=5,
                max_df=0.80,
                stop_words="english",
                sublinear_tf=True,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(self.df_chunks["chunk_text"])

            self.df_chunks.to_pickle(df_path)
            with open(vec_path, "wb") as f:
                pickle.dump(self.vectorizer, f)
            with open(mat_path, "wb") as f:
                pickle.dump(self.tfidf_matrix, f)
            print(f"Index built and cached: {len(self.df_chunks):,} chunks.")

    def _get_embedder(self):
        if self.embedder is None:
            self.embedder = TextEmbedding(model_name=self.embed_model_name)
        return self.embedder

    def search(self, query: str, top_k: int = 5, candidate_pool: int = 80, topic_hint: str | None = None) -> list[dict]:
        """
        Retrieve the top_k most relevant unique papers for a query.
        1. TF-IDF retrieves top `candidate_pool` chunks.
        2. Dense Embedding Model reranks those chunks semantically.
        3. Deduplicates by paper_id and returns top_k papers with matched excerpt & arXiv URL.
        """
        q_vec = self.vectorizer.transform([query])
        lexical_scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()

        if topic_hint:
            topic_mask = self.df_chunks["topics"].fillna("").str.contains(topic_hint, case=False, regex=False).values
            lexical_scores = lexical_scores + (0.05 * topic_mask)

        top_cand_idx = np.argpartition(lexical_scores, -candidate_pool)[-candidate_pool:]
        top_cand_idx = top_cand_idx[np.argsort(lexical_scores[top_cand_idx])[::-1]]

        candidates = self.df_chunks.iloc[top_cand_idx].copy()
        cand_texts = candidates["chunk_text"].tolist()

        embedder = self._get_embedder()
        q_emb = np.array(list(embedder.embed([query]))[0])
        c_embs = np.array(list(embedder.embed(cand_texts)))

        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        c_norms = c_embs / (np.linalg.norm(c_embs, axis=1, keepdims=True) + 1e-12)
        sem_scores = c_norms @ q_norm

        candidates["semantic_score"] = sem_scores
        candidates = candidates.sort_values("semantic_score", ascending=False)

        results = []
        seen_papers = set()
        for row in candidates.itertuples(index=False):
            if row.paper_id in seen_papers:
                continue
            seen_papers.add(row.paper_id)
            results.append({
                "paper_id": str(row.paper_id),
                "title": str(row.title),
                "arxiv_url": str(row.arxiv_url),
                "categories": str(row.categories),
                "topics": str(row.topics),
                "matched_chunk": str(row.chunk_text),
                "semantic_score": round(float(row.semantic_score), 4),
            })
            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":
    retriever = ResearchRetriever()
    test_query = "galaxy classification using SDSS optical photometry u g r i z bands and spectroscopic redshift"
    hits = retriever.search(test_query, top_k=3, topic_hint="galaxy_properties")
    print(f"Query: {test_query}\n")
    for i, h in enumerate(hits, 1):
        print(f"{i}. [{h['semantic_score']}] {h['title']} ({h['arxiv_url']})")
