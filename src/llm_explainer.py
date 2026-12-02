"""
llm_explainer.py
Local LLM explanation & Q&A generator using Qwen2.5-1.5B-Instruct (GGUF via llama_cpp_python).
Thread-safe for FastAPI/uvicorn using a dedicated lock and safe context settings.
"""
import os
import threading
from llama_cpp import Llama
from src.config import LLM_MODEL_PATH


class LocalLLMExplainer:
    def __init__(self, model_path: str = LLM_MODEL_PATH, n_ctx: int = 2048, n_threads: int = 4):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GGUF model not found at: {model_path}")
        self.model_path = model_path
        self._lock = threading.Lock()
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=256,
            n_threads=n_threads,
            verbose=False,
        )

    def _chat(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.25) -> str:
        with self._lock:
            if hasattr(self.llm, "reset"):
                self.llm.reset()
            resp = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp["choices"][0]["message"]["content"].strip()

    def generate_explanation(self, bridge_result: dict, max_tokens: int = 400, language: str = "en") -> str:
        """Generate a concise, grounded explanation from `xai_research_bridge.explain_with_research` output."""
        pred = bridge_result["predicted_class"]
        feats_lines = "\n".join(
            f"- {f['feature']} ({f['scientific_meaning']}): attribution={f['shap_value']} ({f['direction']})"
            for f in bridge_result["top_shap_features"]
        )
        papers_lines = "\n".join(
            f"- {p['title']} ({p['arxiv_url']}): {p['matched_chunk'][:220]}"
            for p in bridge_result["retrieved_papers"][:3]
        )

        lang_instruction = (
            "Write your entire response in Arabic (العربية). Keep technical terms like SHAP, GALAXY, STAR, QSO, redshift in English."
            if language == "ar"
            else "Respond in clear, concise English (4-6 sentences)."
        )

        system_prompt = (
            "You are an astrophysics & explainable-AI assistant. "
            "Explain the model's classification using the provided feature attributions and retrieved arXiv excerpts. "
            "Explicitly distinguish between model evidence (XAI) and scientific literature context. "
            "Do not claim the papers prove the prediction is right. "
            + lang_instruction
        )
        user_prompt = (
            f"Predicted Class: {pred}\n\n"
            f"Top Influential Features (XAI):\n{feats_lines}\n\n"
            f"Retrieved Scientific Literature Context:\n{papers_lines}\n\n"
            "Provide a clear explanation connecting the XAI features to the astronomical context."
        )
        return self._chat(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=max_tokens,
            temperature=0.2,
        )

    def answer_question(
        self,
        question: str,
        retrieved_papers: list[dict],
        context_info: str | None = None,
        history: list[dict] | None = None,
        max_tokens: int = 380,
        language: str = "en",
    ) -> str:
        """Answer a user's question conversationally, grounded in retrieved arXiv papers when relevant."""
        lang_instruction = (
            "Respond in natural Arabic (العربية) unless the user clearly writes in English."
            if language == "ar"
            else "Respond clearly and helpfully in English (or Arabic if the user writes in Arabic)."
        )
        system_prompt = (
            "You are AstroExplain AI, a friendly and knowledgeable astrophysics & XAI assistant inside the STELLAR dashboard. "
            "You help users understand galaxy/star/quasar classifications, SHAP/XAI feature attributions, and arXiv research. "
            "If arXiv excerpts are provided and relevant, cite their titles/links. "
            "If the user is just chatting or asking a general question, answer naturally and concisely. "
            + lang_instruction
        )

        messages = [{"role": "system", "content": system_prompt}]
        if history:
            for turn in history[-4:]:
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": turn["role"], "content": str(turn["content"])[:500]})

        papers_block = ""
        if retrieved_papers:
            papers_lines = "\n".join(
                f"[{i}] {p['title']} ({p['arxiv_url']}): {p['matched_chunk'][:200]}"
                for i, p in enumerate(retrieved_papers[:3], 1)
            )
            papers_block = f"Relevant arXiv Excerpts:\n{papers_lines}\n\n"

        ctx_block = f"Dashboard Context: {context_info}\n\n" if context_info else ""
        user_prompt = f"{ctx_block}{papers_block}User: {question}"
        messages.append({"role": "user", "content": user_prompt})

        return self._chat(messages, max_tokens=max_tokens, temperature=0.35)
