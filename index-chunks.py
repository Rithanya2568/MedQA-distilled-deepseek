import os, json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss
import numpy as np

TEXTBOOK_DIR = "/kaggle/input/textbook-1/data_clean/textbooks/en"   # set to your path with .txt files
INDEX_OUT = "/kaggle/working/faiss.index"
CHUNKS_OUT = "/kaggle/working/chunks.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # fast & good

# 1) Read all textbook text
docs = []
for fname in sorted(os.listdir(TEXTBOOK_DIR)):
    p = os.path.join(TEXTBOOK_DIR, fname)
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            docs.append(f.read())

# 2) Chunking strategy
chunker = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
chunks = []
for d in docs:
    chunks.extend(chunker.split_text(d))
print("Chunks:", len(chunks))

# 3) Embed chunks
embedder = SentenceTransformer(EMBED_MODEL)
embeddings = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

# 4) Normalize and build FAISS index (inner product for cosine)
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, INDEX_OUT)

# 5) Save chunks
with open(CHUNKS_OUT, "w", encoding="utf-8") as f:
    json.dump(chunks, f)

print("Saved index to", INDEX_OUT)
print("Saved chunks to", CHUNKS_OUT)
