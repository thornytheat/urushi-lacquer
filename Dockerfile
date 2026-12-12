FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

EXPOSE 18611

CMD ["python3", "-m", "urushi_lacquer.cli", "serve", "--host", "0.0.0.0", "--port", "18611", "--db", "/tmp/urushi_lacquer.db"]
