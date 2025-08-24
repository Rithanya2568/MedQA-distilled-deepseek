import json
import re
import unicodedata
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import faiss
import os

# ===== CONFIG =====
INDEX_OUT = "/kaggle/working/faiss.index"
CHUNKS_OUT = "/kaggle/working/chunks.json"
TEST_JSONL = "/kaggle/input/textbook-1/data_clean/questions/US/test.jsonl"
OUT_PRED = "/kaggle/working/predictions_rag_no_ft.jsonl"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 6
MAX_NEW = 32  # for letter output
BATCH_SIZE = 16  # adjust to your GPU memory
MODEL_ID = "deepseek-ai/deepseek-r1-distill-qwen-1.5b"

# ===== Load FAISS + Chunks =====
index = faiss.read_index(INDEX_OUT)
with open(CHUNKS_OUT, "r", encoding="utf-8") as f:
    chunks = json.load(f)
embedder = SentenceTransformer(EMBED_MODEL)

# ===== Load 4-bit Quantized Model =====
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    load_in_4bit=True,
    device_map="auto"
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ===== Helpers =====
def norm_text(x: str) -> str:
    if x is None: return ""
    s = unicodedata.normalize("NFKC", str(x)).strip()
    return re.sub(r"\s+", " ", s).lower()

def extract_letter(pred_text: str):
    """Extract first valid letter A-E from model output"""
    if not pred_text:
        return None
    s = norm_text(pred_text)
    m = re.search(r"\b([a-e])\b", s)
    if m: return m.group(1).upper()
    m = re.search(r"\b([a-e])[.)=: -]", s)
    if m: return m.group(1).upper()
    return None

def letter_to_index(letter: str):
    return ord(letter.upper()) - ord('A')

def get_option_text(options, letter: str):
    if options is None or letter is None:
        return None
    if isinstance(options, dict):
        return options.get(letter) or options.get(letter.lower()) or options.get(letter + ".") or options.get(letter.lower() + ".")
    if isinstance(options, list):
        idx = letter_to_index(letter)
        if 0 <= idx < len(options):
            return options[idx]
    return None

def retrieve_contexts(query, k=TOP_K):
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
    prompt += "Question:\n" + question + "\n"
    prompt += "Options:\n"
    for k, v in options.items():
        prompt += f"{k}. {v}\n"
    prompt += "Answer (only letter A/B/C/D/E):"
    return prompt

# ===== Load Test Items =====
lines = []
with open(TEST_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        lines.append(json.loads(line))

print(f"⭐ Loaded {len(lines)} test items. Starting RAG inference...")

# ===== Generate Predictions Batch-wise =====
if os.path.exists(OUT_PRED):
    os.remove(OUT_PRED)  # remove old predictions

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
        generated_letter = extract_letter(ans)
        pred_text = get_option_text(options, generated_letter)

        out_obj = {
            "question": q_text,
            "options": options,
            "answer": generated_letter,
            "answer_text": pred_text,
            "contexts": ctxs,
            "gold": ex.get("answer") or ex.get("answer_idx")
        }
        out_lines.append(out_obj)

    # append batch predictions to file
    with open(OUT_PRED, "a", encoding="utf-8") as f:
        for o in out_lines:
            f.write(json.dumps(o) + "\n")

print(f"✅ RAG inference completed. Predictions saved → {OUT_PRED}")
