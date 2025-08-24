import json, re, unicodedata, re, pandas as pd
from pathlib import Path

# ===== Paths =====
TEST_FILE = "/kaggle/input/textbook-1/data_clean/questions/US/test.jsonl"  # supports .jsonl or .json
PRED_FILE = "/kaggle/working/predictions_rag_no_ft.jsonl"                             # produced by your Code 3
OUT_CSV   = "/kaggle/working/eval_bit.csv"

# ===== Helpers =====
def norm_text(x: str) -> str:
    if x is None:
        return ""
    s = unicodedata.normalize("NFKC", str(x)).strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()

def load_json_or_jsonl(path: str):
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    else:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
            return obj if isinstance(obj, list) else obj.get("data", [])

def make_key(obj, fallback_idx=None):
    # Prefer explicit id; else normalize question text; else fallback index
    if "id" in obj and obj["id"] is not None:
        return ("id", str(obj["id"]))
    q = obj.get("question") or obj.get("stem") or obj.get("prompt")
    if q:
        return ("q", norm_text(q))
    return ("idx", str(fallback_idx) if fallback_idx is not None else "na")

def extract_letter(pred_answer_raw: str):
    """
    Returns an uppercase letter A–Z if present, else None.
    Accepts forms like 'A', 'a', 'A.', 'Option C', 'C) Gallstones', etc.
    Falls back to digits 0–25 -> A–Z if only a number is present.
    """
    if not pred_answer_raw:
        return None
    s = norm_text(pred_answer_raw)

    # find first standalone letter a–z
    m = re.search(r"\b([a-z])\b", s)
    if m:
        return m.group(1).upper()

    # or letter followed by punctuation
    m = re.search(r"\b([a-z])[.)=: -]", s)
    if m:
        return m.group(1).upper()

    # 'option c', 'answer: b'
    m = re.search(r"\b(option|answer)\s*[:\-]?\s*([a-z])\b", s)
    if m:
        return m.group(2).upper()

    # digit -> letter (0->A, 1->B, ...)
    m = re.search(r"\b([0-9]{1,2})\b", s)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < 26:
            return chr(ord('A') + idx)

    return None

def letter_to_index(letter: str) -> int:
    return ord(letter.upper()) - ord('A')

def get_option_text(options, letter: str):
    """
    Return the option text corresponding to 'letter' from various possible option formats:
    - dict with letter keys: {"A":"...", "B":"..."}
    - list: ["optA", "optB", ...] (A->0, B->1, ...)
    - dict with numeric keys (0/1/2 or "0"/"1"/"2")
    Returns None if not found.
    """
    if options is None:
        return None

    # Case 1: dict with letter keys
    if isinstance(options, dict):
        # Direct letter key
        if letter in options:
            return options[letter]
        # Sometimes keys are lowercase
        if letter.lower() in options:
            return options[letter.lower()]
        # Dict with numeric keys (0,1,2) or strings "0","1","2"
        idx = letter_to_index(letter)
        if idx in options:
            return options[idx]
        if str(idx) in options:
            return options[str(idx)]
        # Some datasets store like {"A.": "..."}
        if (letter + ".") in options:
            return options[letter + "."]
        if (letter.lower() + ".") in options:
            return options[letter.lower() + "."]

    # Case 2: list/tuple
    if isinstance(options, (list, tuple)):
        idx = letter_to_index(letter)
        if 0 <= idx < len(options):
            return options[idx]

    return None

# ===== Load data =====
gold_rows = load_json_or_jsonl(TEST_FILE)
pred_rows = load_json_or_jsonl(PRED_FILE)

# Index predictions by key
pred_index = {}
for i, p in enumerate(pred_rows):
    k = make_key(p, fallback_idx=i)
    pred_index[k] = p

# ===== Evaluate by text match =====
records = []
correct = 0
missing = []
letter_not_found = 0
option_not_found = 0
gold_missing = 0

for i, g in enumerate(gold_rows):
    k = make_key(g, fallback_idx=i)
    p = pred_index.get(k)
    if p is None:
        missing.append(i)
        continue

    # Model output letter (from predictions.jsonl)
    pred_raw = (p.get("answer") or "").strip()
    pred_letter = extract_letter(pred_raw)

    if not pred_letter:
        letter_not_found += 1

    # Option text from test.json(l) using predicted letter
    options = g.get("options")
    pred_text = get_option_text(options, pred_letter) if pred_letter else None
    if pred_text is None:
        option_not_found += 1

    # Gold text from predictions.jsonl
    gold_text = p.get("gold")
    if gold_text is None:
        gold_missing += 1

    ok = (norm_text(pred_text) == norm_text(gold_text)) if (pred_text and gold_text) else False
    if ok:
        correct += 1

    records.append({
        "key": f"{k[0]}:{k[1]}",
        "question": g.get("question") or g.get("stem") or g.get("prompt"),
        "predicted_letter": pred_letter,
        "predicted_option_text": pred_text,
        "gold_text_from_predictions": gold_text,
        "is_correct": ok
    })

total = len(records)
acc = (correct / total * 100.0) if total else 0.0

print(f"✅ Evaluated {total} aligned items (missing {len(missing)} predictions).")
print(f"Accuracy (by text) = {acc:.2f}% ({correct}/{total})")
print(f"Notes: letter_not_found={letter_not_found}, option_not_found={option_not_found}, gold_missing={gold_missing}")

df = pd.DataFrame(records)
df.to_csv(OUT_CSV, index=False)
print(f"Saved detailed results → {OUT_CSV}")
