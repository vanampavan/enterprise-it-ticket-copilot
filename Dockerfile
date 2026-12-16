FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m src.prepare_data && python -m src.train_classifier
EXPOSE 8000
CMD ["sh", "-c", "python -m src.build_kb && uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
