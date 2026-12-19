FROM python:3.10-slim

# non-root user, required by Hugging Face
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user app ./app

# database and embedding model live here
RUN mkdir -p $HOME/data
ENV CHECKPOINT_DB=/home/user/data/checkpoints.db
ENV FASTEMBED_CACHE_PATH=/home/user/data/fastembed

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]