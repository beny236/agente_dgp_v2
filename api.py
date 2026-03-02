"""
api.py — API FastAPI para el Agente DGP v2
==========================================
Endpoints:
  GET  /             → Frontend (index.html)
  GET  /health       → Health check + estadísticas
  POST /api/consultar → Consulta al agente
  GET  /api/stats    → Métricas de tokens y costos
  POST /api/rag/rebuild → Fuerza reconstrucción del vectorstore
"""

import time
import uuid
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*Pydantic V1.*", category=UserWarning)

from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent_core import DGPAgent, AgentResponse
from cache_system import SimpleCache

# ─── Configuración ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"

app = FastAPI(
    title="Agente DGP-SEP v2",
    description="Asistente con RAG + MCP para la Dirección General de Profesiones",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Singletons ───────────────────────────────────────────────────────────────
_agent: DGPAgent | None = None
_cache = SimpleCache(ttl_seconds=3600)


def get_agent() -> DGPAgent:
    global _agent
    if _agent is None:
        _agent = DGPAgent()
    return _agent


# ─── Modelos Pydantic ─────────────────────────────────────────────────────────
class ConsultaRequest(BaseModel):
    pregunta: str = Field(..., min_length=3, max_length=500)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    use_cache: bool = True


class ConsultaResponse(BaseModel):
    respuesta: str
    session_id: str
    route_used: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    from_cache: bool


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>DGP Agent v2 — API activa</h1><p>Usa POST /api/consultar</p>")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    agent = get_agent()
    return {
        "status": "ok",
        "version": "2.0.0",
        "service": "agente-dgp-sep",
        "token_stats": agent.token_log.global_summary(),
        "cache_entries": len(_cache.cache),
    }


@app.get("/api/stats")
def stats():
    """Métricas de consumo de tokens y costos en tiempo real."""
    agent = get_agent()
    return {
        "global": agent.token_log.global_summary(),
        "cache_hits": len(_cache.cache),
    }


@app.post("/api/consultar", response_model=ConsultaResponse)
async def consultar(body: ConsultaRequest, request: Request):
    pregunta = body.pregunta.strip()
    session_id = body.session_id

    # ── Verificar caché (antes de tocar el agente) ──────────────────────────
    if body.use_cache:
        cached = _cache.get(pregunta)
        if cached:
            return ConsultaResponse(
                respuesta=cached["respuesta"],
                session_id=session_id,
                route_used=cached["route"],
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                latency_ms=0.0,
                from_cache=True,
            )

    # ── Invocar agente ────────────────────────────────────────────────────────
    try:
        agent = get_agent()
        result: AgentResponse = agent.chat(pregunta, session_id=session_id)
    except EnvironmentError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno: {e}")

    # ── Calcular costo ────────────────────────────────────────────────────────
    from token_logger import GROQ_PRICING
    import os
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    pricing = GROQ_PRICING.get(model, GROQ_PRICING["default"])
    cost = round(
        (result.tokens_in / 1_000_000) * pricing["input"]
        + (result.tokens_out / 1_000_000) * pricing["output"],
        8,
    )

    # ── Guardar en caché si fue exitoso ───────────────────────────────────────
    if body.use_cache and result.route_used not in ("human_handoff", "reject"):
        _cache.set(pregunta, {
            "respuesta": result.text,
            "route": result.route_used,
        })

    return ConsultaResponse(
        respuesta=result.text,
        session_id=session_id,
        route_used=result.route_used,
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        cost_usd=cost,
        latency_ms=result.latency_ms,
        from_cache=False,
    )


@app.post("/api/rag/rebuild")
def rag_rebuild():
    """Fuerza reconstrucción del vectorstore (usar cuando se actualicen los .md)."""
    try:
        agent = get_agent()
        agent.rag.rebuild()
        return {"status": "ok", "message": "Vectorstore reconstruido exitosamente"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/cache")
def clear_cache():
    """Limpia el caché de respuestas."""
    _cache.clear()
    return {"status": "ok", "message": "Caché limpiado"}


@app.get("/api/tools")
def list_tools():
    """Lista las herramientas MCP disponibles."""
    agent = get_agent()
    return {"tools": agent.mcp.list_tools()}


# ─── Inicio ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
