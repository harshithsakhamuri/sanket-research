# Backend image: API + core library + dataset. The model is trained on first start
# (python -m app.cli bootstrap) if the models volume is empty.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/backend
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Data/ Data/
COPY backend/ backend/
COPY research/ research/
COPY results/ results/
COPY figures/ figures/

WORKDIR /app/backend
EXPOSE 8000
CMD ["sh", "-c", "python -m app.cli bootstrap && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
