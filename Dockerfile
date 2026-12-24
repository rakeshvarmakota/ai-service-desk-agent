FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Data (tickets, saved conversations, search index, downloaded model) goes in /data,
# so a mounted volume keeps it when the container is removed.
RUN mkdir -p /data
ENV TICKETS_DB=/data/tickets.db SESSIONS_DB=/data/sessions.db INDEX_CACHE_DIR=/data/index_cache HF_HOME=/data/huggingface

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]