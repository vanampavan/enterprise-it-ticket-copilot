from pathlib import Path
import json, os
import faiss
from sentence_transformers import SentenceTransformer
ROOT=Path(__file__).resolve().parents[1]
INDEX_DIR=ROOT/"models"/"faiss_index"
MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
class RAGEngine:
    def __init__(self):
        index_path=INDEX_DIR/"sops.index"; chunks_path=INDEX_DIR/"chunks.json"
        if not index_path.exists() or not chunks_path.exists(): raise RuntimeError("SOP index is missing. Run python -m src.build_kb")
        self.model=SentenceTransformer(MODEL_NAME)
        self.index=faiss.read_index(str(index_path))
        self.chunks=json.loads(chunks_path.read_text(encoding="utf-8"))
    def retrieve(self, query, top_k=4):
        q=self.model.encode([query],normalize_embeddings=True,convert_to_numpy=True).astype("float32")
        scores, ids=self.index.search(q, min(top_k,len(self.chunks)))
        return [{**self.chunks[int(i)],"score":float(score)} for score,i in zip(scores[0],ids[0]) if int(i)>=0]
    def draft_reply(self, query, chunks):
        context="\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
        prompt=("You are an L1 IT support assistant. Draft concise troubleshooting guidance using ONLY the SOP evidence below. "
                "Do not invent steps, request passwords/MFA codes, or claim to have performed actions. Cite SOP filenames. "
                "If evidence is insufficient, say a human technician must review.\n\n"
                f"Ticket: {query}\n\nSOP evidence:\n{context}")
        provider=os.getenv("LLM_PROVIDER","gemini").lower()
        if provider=="openai" and os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            response=OpenAI().responses.create(model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"),input=prompt)
            return response.output_text
        if provider=="gemini" and os.getenv("GEMINI_API_KEY"):
            from google import genai
            client=genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            response=client.models.generate_content(model=os.getenv("GEMINI_MODEL","gemini-2.0-flash"),contents=prompt)
            return response.text or "Unable to draft a response. Please escalate to a human technician."
        sources=", ".join(sorted({c["source"] for c in chunks}))
        return ("Suggested L1 checks based on the retrieved internal procedure:\n\n"+"\n\n".join(c["text"] for c in chunks[:2])+f"\n\nSources: {sources}\n\nPlease stop and contact the service desk if these checks do not resolve the issue.")
