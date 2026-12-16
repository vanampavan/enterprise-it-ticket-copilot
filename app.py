from __future__ import annotations
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from src.database import init_db, save_ticket, get_analytics
from src.train_classifier import load_models
from src.rag_engine import RAGEngine
from src.guardrails import decide_action

load_dotenv()
app = FastAPI(title="Enterprise IT Ticket Copilot", version="1.0.0")
templates = Jinja2Templates(directory="templates")
models = None
rag = None

class TicketInput(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=10, max_length=5000)

@app.on_event("startup")
def startup():
    global models, rag
    init_db()
    try:
        models = load_models()
    except Exception:
        models = None
    try:
        rag = RAGEngine()
    except Exception:
        rag = None

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/healthz")
def healthz():
    return {"status":"ok", "classifier_loaded": models is not None, "rag_loaded": rag is not None}

@app.post("/api/tickets")
def triage(payload: TicketInput):
    started = time.perf_counter()
    if models is None:
        raise HTTPException(503, "Classifier artifacts missing. Run python -m src.train_classifier")
    text = f"{payload.title}. {payload.description}"
    category, category_conf = models["category"].predict_with_confidence(text)
    priority, priority_conf = models["priority"].predict_with_confidence(text)
    confidence = min(category_conf, priority_conf)
    chunks = rag.retrieve(text, top_k=4) if rag else []
    top_similarity = chunks[0]["score"] if chunks else 0.0
    action = decide_action(confidence, top_similarity)
    if action == "AUTO_DRAFT_L1":
        reply = rag.draft_reply(text, chunks) if rag else "SOP retrieval is unavailable. Please escalate to the service desk."
        if not chunks:
            action = "ESCALATE_TO_HUMAN"
    else:
        reply = "This ticket needs human review because prediction confidence or SOP evidence did not meet the safety threshold."
    latency = round((time.perf_counter()-started)*1000, 2)
    result = {"category":category,"category_confidence":round(category_conf,4),"priority":priority,"priority_confidence":round(priority_conf,4),"confidence":round(confidence,4),"action":action,"similarity":round(top_similarity,4),"sop_chunks":chunks,"reply":reply,"latency_ms":latency}
    save_ticket(payload.title, payload.description, result)
    return result

@app.get("/api/analytics")
def analytics():
    return get_analytics()
