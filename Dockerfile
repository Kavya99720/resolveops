# One Python image for three jobs: the init step, Commerce (8003) and the Agent API (8002).
# The command is chosen in docker-compose.yml. No secrets are built in: keys come from the environment.
FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/cache/fastembed \
    HF_HOME=/cache/hf

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY alembic.ini ./
COPY migrations ./migrations
COPY services ./services
COPY scripts ./scripts
COPY policies ./policies
COPY config ./config

# Run as a normal user. /cache holds the downloaded embedding model (a volume in compose).
RUN useradd --create-home app && mkdir -p /cache && chown -R app /cache
USER app
