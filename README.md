# Enterprise IT Ticket Triage & Auto-Resolution Copilot

AI-assisted IT service desk prototype combining supervised ticket triage with grounded SOP retrieval and human-escalation guardrails.

## Architecture
- TF-IDF + calibrated LinearSVC classifiers predict five support categories and four priorities.
- Sentence Transformers `all-MiniLM-L6-v2` embeds Markdown SOPs; FAISS retrieves relevant chunks.
- Confidence below `0.65` or top SOP cosine similarity below `0.35` results in `ESCALATE_TO_HUMAN`.
- Gemini or OpenAI can draft responses from retrieved evidence; otherwise an offline template is used.
- FastAPI + SQLite record predictions, decisions, citations, and latency.

## Run locally (Python 3.11+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.prepare_data
python -m src.train_classifier
python -m src.build_kb
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000`; API docs: `/docs`. Initial embedding-model download requires internet.

## LLM configuration
Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`, or `LLM_PROVIDER=openai` and `OPENAI_API_KEY`. Never commit real keys. Without a key, offline template drafting is used.

## Docker
```bash
docker build -t enterprise-it-ticket-copilot .
docker run --rm -p 8000:8000 --env-file .env enterprise-it-ticket-copilot
```

## API
- `POST /api/tickets` — triage, retrieval, and response drafting.
- `GET /api/analytics` — dashboard aggregates.
- `GET /healthz` — health check.
- `GET /docs` — OpenAPI docs.

## Limitations and responsible use
Educational portfolio prototype, not a production ITSM product. The included dataset is small and synthetic; its scores are not enterprise performance claims. Evaluate with representative, permissioned, de-identified organizational data before deployment. LLM output is a draft, not autonomous execution. Human approval is required before changes to accounts, devices, access, or infrastructure. Replace illustrative SOPs with approved organization procedures.

## License
Add a license only after selecting terms appropriate for your work and included data/dependencies.
