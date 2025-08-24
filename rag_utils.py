import faiss
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import re
import unicodedata
from tqdm import tqdm
from collections import Counter

# Helper: normalize text
def norm_text(x: str) -> str:
    if x is None:
        return ""
    s = unicodedata.normalize("NFKC", str(x)).strip()
    return re.sub(r"\s+", " ", s).lower()

class RAGPipeline:
    def __init__(self, index_path="data/faiss.index", chunks_path="data/chunks.json", embed_model="sentence-transformers/all-MiniLM-L6-v2", top_k=6):
        self.embedder = SentenceTransformer(embed_model)
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.top_k = top_k

    def retrieve_contexts(self, query, k=None, threshold=0.7):
        """Hybrid RAG: Adaptive + Corrective retrieval"""
        if k is None:
            k = self.top_k

        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb, k * 2)  # fetch more to filter

        selected_chunks = []
        for score, idx in zip(D[0], I[0]):
            if score >= threshold:
                selected_chunks.append((score, self.chunks[idx]))

        # fallback if nothing meets threshold
        if not selected_chunks:
            selected_chunks = list(zip(D[0][:k], [self.chunks[i] for i in I[0][:k]]))

        # Corrective re-rank: boost chunks containing key query terms
        query_terms = set(norm_text(query).split())
        def relevance(chunk_tuple):
            text = norm_text(chunk_tuple[1])
            return sum(1 for t in query_terms if t in text)
        selected_chunks.sort(key=relevance, reverse=True)

        # return top-K
        return [c[1] for c in selected_chunks[:k]]

    def build_prompt(self, query, context, options=None):
        """
        Build prompt for LLM.
        options: dict of MCQ options {"A": "text", ...}
        """
        prompt = f"Answer the question using the context below.\n\nContext:\n{context}\n\nQuestion: {query}\n"
        if options:
            prompt += "Options:\n"
            for k, v in options.items():
                prompt += f"{k}. {v}\n"
            prompt += "Answer (only letter A/B/C/D/E):"
        else:
            prompt += "Answer:"
        return prompt

    def answer(self, query, model, options=None):
        """
        Return LLM response for the query.
        model: huggingface pipeline or callable
        options: dict for MCQ
        """
        ctx_chunks = self.retrieve_contexts(query)
        context = " ".join(ctx_chunks)
        prompt = self.build_prompt(query, context, options)
        response = model(prompt, max_new_tokens=128, do_sample=False)
        return response[0]["generated_text"]
