# ══════════════════════════════════════════════════════
# Dockerfile — Agente DGP-SEP v2
# Build: docker build -t agente-dgp:v2 .
# Run:   docker run -p 8000:8000 --env-file .env agente-dgp:v2
# ══════════════════════════════════════════════════════

FROM python:3.11-slim

# Metadatos
LABEL maintainer="DGP-SEP DevTeam"
LABEL version="2.0.0"
LABEL description="Agente DGP con RAG + MCP"

# Variables de entorno del sistema
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── Instalar dependencias del sistema ─────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Instalar dependencias Python ──────────────────────
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── Descargar modelo de embeddings en build time ──────
# (Evita descarga en primera request → latencia inicial eliminada)
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

# ── Copiar código fuente ───────────────────────────────
COPY . .

# ── Crear directorios necesarios ──────────────────────
RUN mkdir -p logs knowledge static

# ── Usuario no-root para seguridad ────────────────────
RUN useradd -m -u 1000 dgpagent && \
    chown -R dgpagent:dgpagent /app
USER dgpagent

# ── Persistencia de vectorstore ───────────────────────
VOLUME ["/app/chroma_db_v2", "/app/logs"]

# ── Health check ──────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

# ── Inicio ────────────────────────────────────────────
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
