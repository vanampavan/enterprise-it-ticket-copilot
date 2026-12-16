# Enterprise IT Ticket Triage & Auto-Resolution Copilot

A FastAPI-based IT support prototype that classifies incoming tickets, retrieves relevant SOP evidence, and drafts a cited L1 response. Low-confidence or weakly grounded cases are routed to human review.

## Features
- TF-IDF + calibrated LinearSVC models for ticket category and priority.
- SentenceTransformer embeddings and FAISS cosine-similarity retrieval over five example SOPs.
- Guardrails: auto-draft only when both classifier confidence scores are at least 0.65 and the best SOP similarity is at least 0.35.
- Gemini/OpenAI drafting with an offline SOP-based fallback.
- SQLite audit history and analytics dashboard.
- Docker deployment and GitHub Actions CI.

> Demo only: included ticket data is synthetic and small. Model confidence is a routing signal, not a guarantee. Validate with approved, de-identified historical data before operational use.

## Run locally (Python 3.11+)
```bash
git clone https://github.com/vanampavan/enterprise-it-ticket-copilot.git
cd enterprise-it-ticket-copilot
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.prepare_data
python -m src.train_classifier
python -m src.build_kb
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and API docs at /docs. The first knowledge-base build downloads the embedding model.

## Environment
Copy .env.example to .env and optionally set GEMINI_API_KEY or OPENAI_API_KEY. Other settings:
- DATABASE_PATH (default data/tickets.db)
- CLASSIFICATION_THRESHOLD (default 0.65)
- SOP_SIMILARITY_THRESHOLD (default 0.35)
- TOP_K_SOPS (default 3)

Without an API key, the system uses a deterministic offline response template. No ticket action is executed automatically.

## API
- GET /healthz — model and retrieval readiness
- POST /api/tickets — submit { "title": "...", "description": "..." }
- GET /api/tickets?limit=50 — recent tickets
- GET /api/analytics — aggregate metrics

## Docker
```bash
docker build -t enterprise-it-ticket-copilot .
docker run --rm -p 7860:7860 enterprise-it-ticket-copilot
```
The image trains the demo classifiers and builds the SOP index during image build. Persist /app/data for SQLite; use managed PostgreSQL for multi-instance production.

## Security before real use
Add authentication and role-based access, request limits, PII/secret redaction, retention and deletion controls, encryption, audit access policies, prompt-injection defenses, monitoring, backups, and human approval for operational changes. Do not include proprietary tickets or internal SOPs without authorization.

## License
Add a suitable license before public distribution. Review all third-party data and model terms.
