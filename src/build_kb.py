"""Build section-level SOP documents with explicit retrieval context."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SOP_DIR = ROOT / "data" / "sops"
INDEX_DIR = ROOT / "models" / "faiss_index"


def split_sections(text):
    title = ""
    current_heading = ""
    body = []
    sections = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped.lstrip("# ").strip()
        elif stripped.startswith("## "):
            if body:
                sections.append((current_heading or title, "\n".join(body).strip()))
                body = []
            current_heading = stripped.lstrip("# ").strip()
        elif stripped:
            body.append(stripped)
    if body:
        sections.append((current_heading or title, "\n".join(body).strip()))
    return title, sections


def main():
    docs = []
    for path in sorted(SOP_DIR.glob("*.md")):
        title, sections = split_sections(path.read_text(encoding="utf-8"))
        for i, (heading, body) in enumerate(sections):
            # Include document title and section heading in the searchable text.
            search_text = f"{title}. {heading}. {body}"
            docs.append({
                "source": path.name,
                "title": title,
                "section": heading,
                "chunk_id": i,
                "text": body,
                "search_text": search_text,
            })
    if not docs:
        raise SystemExit(f"No SOP markdown files found in {SOP_DIR}")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / "metadata.json").write_text(json.dumps(docs, indent=2), encoding="utf-8")
    print(f"Prepared {len(docs)} section-level SOP records")


if __name__ == "__main__":
    main()
