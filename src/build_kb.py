from pathlib import Path
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
ROOT = Path(__file__).resolve().parents[1]
SOP_DIR = ROOT / "data" / "sops"
INDEX_DIR = ROOT / "models" / "faiss_index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
def chunks_from_sops(max_chars: int = 900):
    records=[]
    for path in sorted(SOP_DIR.glob("*.md")):
        text=path.read_text(encoding="utf-8")
        paragraphs=[p.strip() for p in text.split("\n\n") if p.strip()]
        current=""
        for para in paragraphs:
            if len(current)+len(para)>max_chars and current:
                records.append({"source":path.name,"text":current.strip()}); current=para
            else: current=(current+"\n\n"+para).strip()
        if current: records.append({"source":path.name,"text":current.strip()})
    return records
def main():
    INDEX_DIR.mkdir(parents=True,exist_ok=True)
    records=chunks_from_sops()
    if not records: raise RuntimeError(f"No SOP files found in {SOP_DIR}")
    model=SentenceTransformer(MODEL_NAME)
    vectors=model.encode([r["text"] for r in records],normalize_embeddings=True,convert_to_numpy=True)
    vectors=np.asarray(vectors,dtype="float32")
    index=faiss.IndexFlatIP(vectors.shape[1]); index.add(vectors)
    faiss.write_index(index,str(INDEX_DIR/"sops.index"))
    (INDEX_DIR/"chunks.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    print(f"Built FAISS index with {len(records)} SOP chunks")
if __name__=="__main__": main()
