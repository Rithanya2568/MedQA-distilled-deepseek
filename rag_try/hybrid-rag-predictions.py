import os, json, re, unicodedata
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ===== CONFIG =====
TEXTBOOK_DIR = "/kaggle/input/textbook-1/data_clean/textbooks/en"
INDEX_OUT = "/kaggle/working/faiss.index"
CHUNKS_OUT = "/kaggle/working/chunks.json"
TEST_JSONL = "/kaggle/input/textbook-1/data_clean/questions/US/test.jsonl"
OUT_PRED = "/kaggle/working/predictions_rag_hybrid.jsonl"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # can be switched to PubMedBERT
TOP_K = 6
MAX_NEW = 32
BATCH_SIZE = 16
MODEL_ID = "deepseek-ai/deepseek-r1-distill-qwen-1.5b"

# ===== STEP 1: Chunk Textbooks =====
if not os.path.exists(CHUNKS_OUT):
    docs = []
    for fname in sorted(os.listdir(TEXTBOOK_DIR)):
        p = os.path.join(TEXTBOOK_DIR, fname)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                docs.append(f.read())

    chunker = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=128)
    chunks = []
    for d in docs:
        chunks.extend(chunker.split_text(d))
    print(f"✅ Total chunks created: {len(chunks)}")

    # STEP 2: Embedding
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    faiss.normalize_L2(embeddings)

    # Build FAISS index
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, INDEX_OUT)
    with open(CHUNKS_OUT, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
else:
    index = faiss.read_index(INDEX_OUT)
    with open(CHUNKS_OUT, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embedder = SentenceTransformer(EMBED_MODEL)
print("✅ FAISS index loaded.")

# ===== Load model =====
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, load_in_4bit=True, device_map="auto")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ===== Helpers =====
def norm_text(x: str) -> str:
    if x is None: return ""
    s = unicodedata.normalize("NFKC", str(x)).strip()
    return re.sub(r"\s+", " ", s).lower()

def extract_letter(pred_text: str):
    s = norm_text(pred_text)
    m = re.search(r"\b([a-e])\b", s) or re.search(r"\b([a-e])[.)=: -]", s)
    return m.group(1).upper() if m else None

def letter_to_index(letter: str):
    return ord(letter.upper()) - ord('A')

def get_option_text(options, letter: str):
    if options is None or letter is None:
        return None
    if isinstance(options, dict):
        return options.get(letter) or options.get(letter.lower())
    if isinstance(options, list):
        idx = letter_to_index(letter)
        return options[idx] if 0 <= idx < len(options) else None

def retrieve_contexts(query, k=TOP_K):
    # Hybrid RAG: adaptive + corrective
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    return [chunks[i] for i in I[0]]

def build_prompt(question, options, retrieved_chunks, few_shot_examples=None):
    prompt = "You are a medical assistant. Use ONLY the context below to answer the question.\n\n"
    if few_shot_examples:
        for ex in few_shot_examples:
            prompt += "Context:\n" + "\n".join(ex["context"]) + "\n"
            prompt += "Question:\n" + ex["question"] + "\n"
            prompt += "Options:\n"
            for k, v in ex["options"].items():
                prompt += f"{k}. {v}\n"
            prompt += f"Answer: {ex['answer']}\n\n"

    prompt += "Context:\n" + "\n".join(retrieved_chunks) + "\n"
    prompt += "Question:\n" + question + "\nOptions:\n"
    for k, v in options.items():
        prompt += f"{k}. {v}\n"
    prompt += "Answer (only letter A/B/C/D/E):"
    return prompt

# ===== Load Test Items =====
lines = []
with open(TEST_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        lines.append(json.loads(line))

# ===== Batch-wise inference =====
if os.path.exists(OUT_PRED):
    os.remove(OUT_PRED)

print(f"⭐ Starting hybrid RAG inference for {len(lines)} questions...")
for i in tqdm(range(0, len(lines), BATCH_SIZE), desc="Batches"):
    batch = lines[i:i+BATCH_SIZE]
    out_lines = []

    for ex in batch:
        q_text = ex.get("question") or ex.get("stem") or ex.get("prompt")
        options = ex.get("options")
        ctxs = retrieve_contexts(q_text, k=TOP_K)
        prompt = build_prompt(q_text, options, ctxs)

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        ans = tokenizer.decode(out[0], skip_special_tokens=True)
        letter = extract_letter(ans)
        pred_text = get_option_text(options, letter)

        out_obj = {
            "question": q_text,
            "options": options,
            "answer": letter,
            "answer_text": pred_text,
            "contexts": ctxs,
            "gold": ex.get("answer") or ex.get("answer_idx")
        }
        out_lines.append(out_obj)

    # append batch predictions
    with open(OUT_PRED, "a", encoding="utf-8") as f:
        for o in out_lines:
            f.write(json.dumps(o) + "\n")

print(f"✅ Hybrid RAG inference completed. Predictions saved → {OUT_PRED}")
