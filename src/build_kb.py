"""Build a FAISS cosine-similarity index from SOP markdown files."""
from pathlib import Path
import json, numpy as np, faiss
from sentence_transformers import SentenceTransformer
ROOT=Path(__file__).resolve().parents[1]
SOP_DIR=ROOT/"data"/"sops"
INDEX_DIR=ROOT/"models"/"faiss_index"
MODEL="sentence-transformers/all-MiniLM-L6-v2"

def split_sections(text,max_chars=850):
    sections=[s.strip() for s in text.split("\n\n") if s.strip()]
    chunks=[]; current=""
    for section in sections:
        if len(current)+len(section)+2<=max_chars: current=(current+"\n\n"+section).strip()
        else:
            if current: chunks.append(current)
            if len(section)>max_chars:
                chunks.extend(section[i:i+max_chars] for i in range(0,len(section),max_chars)); current=""
            else: current=section
    if current: chunks.append(current)
    return chunks

def main():
    docs=[]
    for path in sorted(SOP_DIR.glob("*.md")):
        for i,chunk in enumerate(split_sections(path.read_text(encoding="utf-8"))):
            docs.append({"source":path.name,"chunk_id":i,"text":chunk})
    if not docs: raise SystemExit(f"No SOP markdown files found in {SOP_DIR}")
    encoder=SentenceTransformer(MODEL)
    vectors=encoder.encode([d["text"] for d in docs],normalize_embeddings=True,convert_to_numpy=True).astype("float32")
    index=faiss.IndexFlatIP(vectors.shape[1]); index.add(vectors)
    INDEX_DIR.mkdir(parents=True,exist_ok=True)
    faiss.write_index(index,str(INDEX_DIR/"sops.faiss"))
    (INDEX_DIR/"metadata.json").write_text(json.dumps(docs,indent=2),encoding="utf-8")
    print(f"Indexed {len(docs)} SOP chunks")

if __name__=="__main__": main()
