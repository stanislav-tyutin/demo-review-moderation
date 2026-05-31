FROM python:3.14-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN pip install pipenv

COPY Pipfile Pipfile.lock ./
RUN pipenv requirements > requirements.txt && pip install --no-cache-dir -r requirements.txt

RUN mkdir -p data/processed

RUN curl -L -o data/processed/reviews_with_embeddings.parquet \
    https://f003.backblazeb2.com/file/ttm-ds-open/reviews_with_embeddings.parquet

COPY data/few_shots.json data/moderator_feedback.json data/

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')"

COPY config.py live.py ./
COPY src/ src/

ENV OPENROUTER_API_KEY="" LLM_MODEL="anthropic/claude-3-haiku"

ENTRYPOINT ["python", "live.py"]
