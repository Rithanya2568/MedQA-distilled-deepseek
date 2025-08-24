import os
import re
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from transformers import pipeline
from rag_utils import RAGPipeline

# ===== FastAPI app =====
app = FastAPI(title="MedQA MCQ")

# Templates folder (safe absolute path)
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

# ===== Load RAG + model =====
rag = RAGPipeline(index_path="data/faiss.index", chunks_path="data/chunks.json",top_k=6 )
model_id = "deepseek-ai/deepseek-r1-distill-qwen-1.5b"
model = pipeline("text-generation", model=model_id)

# ===== MCQ Answer Function =====
def answer_mcq(query, options, model, rag_pipeline):
    import re
    # Retrieve context using RAGPipeline
    ctx_chunks = rag_pipeline.retrieve_contexts(query)
    context = " ".join(ctx_chunks)  # join chunks into a single string

    # Build prompt
    prompt = rag_pipeline.build_prompt(query, context, options)

    # Generate answer
    response = model(prompt, max_new_tokens=32, do_sample=False)
    ans_text = response[0]["generated_text"]

    # Extract letter from model output
    m = re.search(r"\b([A-E])\b", ans_text.upper())
    letter = m.group(1) if m else None
    text = options.get(letter) if letter else None

    # Return answer + option text + context
    return {"answer": letter, "answer_text": text, "context": context}


# ===== Routes =====
@app.get("/", response_class=HTMLResponse)
def read_form(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/submit", response_class=HTMLResponse)
def submit_form(
    request: Request,
    question: str = Form(...),
    A: str = Form(...),
    B: str = Form(...),
    C: str = Form(...),
    D: str = Form(...),
    E: str = Form(...),
):
    options = {"A": A, "B": B, "C": C, "D": D, "E": E}
    result = answer_mcq(question, options, model, rag)
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "question": question,
            "predicted_answer": result["answer"],
            "predicted_text": result["answer_text"],
            "context": result["context"]
        },
    )
