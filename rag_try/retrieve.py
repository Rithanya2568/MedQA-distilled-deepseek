import json, faiss, numpy as np
from sentence_transformers import SentenceTransformer

INDEX_OUT = "/kaggle/working/faiss.index"
CHUNKS_OUT = "/kaggle/working/chunks.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

index = faiss.read_index(INDEX_OUT)
with open(CHUNKS_OUT, "r", encoding="utf-8") as f:
    chunks = json.load(f)
embedder = SentenceTransformer(EMBED_MODEL)

def retrieve_contexts(query, k=4):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    return [chunks[i] for i in I[0]]

# quick test
print(retrieve_contexts("Right upper quadrant pain after fatty meal", k=3)[0][:300])
