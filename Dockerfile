FROM python:3.10-slim

WORKDIR /app

# install dependencies first, so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# then copy the code
COPY app ./app

# keep the database and the embedding model on a volume
ENV CHECKPOINT_DB=/data/checkpoints.db
ENV FASTEMBED_CACHE_PATH=/data/fastembed

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]