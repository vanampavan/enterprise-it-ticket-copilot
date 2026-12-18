"""FastAPI application for enterprise IT ticket triage and SOP-grounded drafting."""
from contextlib import asynccontextmanager
from pathlib import Path
import os, time
from typing import Literal
import joblib
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from src.database import analytics, init_db, insert_ticket, list_tickets
from src.rag_engine import RAGEngine
from src.guardrails import evaluate_guardrails

ROOT=Path(__file__).resolve().parent
load_dotenv(ROOT/".env")
CLASSIFICATION_THRESHOLD=float(os.getenv("CLASSIFICATION_THRESHOLD","0.65"))
SOP_SIMILARITY_THRESHOLD=float(os.getenv("SOP_SIMILARITY_THRESHOLD","0.25"))
TOP_K_SOPS=int(os.getenv("TOP_K_SOPS","3"))
CATEGORIES=["Network & VPN","Identity & Access","Software & Licensing","Hardware & Device","Email & Collaboration"]
PRIORITIES=["Low","Medium","High","Critical"]

class TicketRequest(BaseModel):
    title: str=Field(min_length=3,max_length=180)
    description: str=Field(min_length=10,max_length=5000)

class TicketResult(BaseModel):
    id:int
    category:str
    category_confidence:float
    priority:str
    priority_confidence:float
    action:Literal["AUTO_DRAFTED","ESCALATE_TO_HUMAN"]
    response:str|None
    provider:str|None
    sop_citations:list[dict]
    max_sop_similarity:float|None
    latency_ms:float
    guardrails:dict

models={}
rag=None

@asynccontextmanager
async def lifespan(app):
    init_db()
    for name in ("category","priority"):
        path=ROOT/"models"/f"{name}_classifier.joblib"
        if path.exists(): models[name]=joblib.load(path)
    if (ROOT/"models"/"faiss_index"/"metadata.json").exists():
        try:
            global rag
            rag=RAGEngine()
        except Exception as exc: print(f"RAG initialization failed: {type(exc).__name__}: {exc}")
    yield

app=FastAPI(title="Enterprise IT Ticket Triage & Auto-Resolution Copilot",version="1.0.0",lifespan=lifespan)
templates=Jinja2Templates(directory=str(ROOT/"templates"))

@app.get("/healthz")
def healthz(): return {"status":"ok","models_loaded":sorted(models.keys()),"rag_ready":rag is not None}

@app.get("/",response_class=HTMLResponse)
def dashboard(request:Request):
    return templates.TemplateResponse(request=request,name="index.html",context={"categories":CATEGORIES,"priorities":PRIORITIES})

@app.post("/api/tickets",response_model=TicketResult)
def create_ticket(ticket:TicketRequest):
    started=time.perf_counter()
    if "category" not in models or "priority" not in models:
        raise HTTPException(status_code=503,detail="Models not trained. Run python -m src.prepare_data && python -m src.train_classifier")
    combined=f"{ticket.title}. {ticket.description}"
    category_model,priority_model=models["category"],models["priority"]
    cp=category_model.predict_proba([combined])[0]; pp=priority_model.predict_proba([combined])[0]
    ci,pi=int(cp.argmax()),int(pp.argmax())
    category,priority=str(category_model.classes_[ci]),str(priority_model.classes_[pi])
    cc,pc=float(cp[ci]),float(pp[pi])
    chunks=rag.retrieve(combined,TOP_K_SOPS) if rag else []
    max_similarity=max((c["similarity"] for c in chunks),default=None)
    decision=evaluate_guardrails(cc,pc,max_similarity,CLASSIFICATION_THRESHOLD,SOP_SIMILARITY_THRESHOLD)
    response,provider=None,None
    citations=[{"source":c["source"],"chunk_id":c["chunk_id"],"similarity":round(c["similarity"],4),"text":c["text"]} for c in chunks]
    if decision.action=="AUTO_DRAFTED" and rag: response,provider=rag.draft(combined,chunks)
    latency=(time.perf_counter()-started)*1000
    record={"title":ticket.title,"description":ticket.description,"category":category,"category_confidence":cc,
      "priority":priority,"priority_confidence":pc,"action":decision.action,"response":response,"provider":provider,
      "sop_citations":citations,"max_sop_similarity":max_similarity,"latency_ms":latency}
    ticket_id=insert_ticket(record)
    return TicketResult(id=ticket_id,category=category,category_confidence=round(cc,4),priority=priority,
      priority_confidence=round(pc,4),action=decision.action,response=response,provider=provider,sop_citations=citations,
      max_sop_similarity=round(max_similarity,4) if max_similarity is not None else None,latency_ms=round(latency,2),
      guardrails={"classification_threshold":CLASSIFICATION_THRESHOLD,"sop_similarity_threshold":SOP_SIMILARITY_THRESHOLD,
      "classification_passed":decision.classification_passed,"retrieval_passed":decision.retrieval_passed})

@app.get("/api/tickets")
def get_tickets(limit:int=50): return {"tickets":list_tickets(max(1,min(limit,200)))}

@app.get("/api/analytics")
def get_analytics(): return analytics()
