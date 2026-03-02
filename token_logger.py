"""
token_logger.py — Monitor de Consumo de Tokens
===============================================
Registra el consumo de tokens por turno en formato JSONL
para análisis de costos y optimización continua.

Permite responder: ¿cuánto cuesta cada tipo de consulta?
¿qué porcentaje de requests van por caché vs LLM?
"""

import json
import time
import logging
from pathlib import Path
from threading import Lock

log = logging.getLogger("token_logger")

# Precios aproximados de Groq (USD por millón de tokens) — actualizar periódicamente
GROQ_PRICING = {
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-70b-versatile": {"input": 0.59, "output": 0.79},
    "gemma2-9b-it": {"input": 0.20, "output": 0.20},
    "default": {"input": 0.10, "output": 0.10},  # Fallback conservador
}


class TokenLogger:
    """
    Logger de tokens thread-safe que escribe en formato JSONL.
    Cada línea es un registro de un turno de conversación.
    
    Campos por registro:
        ts, session_id, route, tokens_in, tokens_out,
        cost_usd, latency_ms, model
    """

    def __init__(self, log_path: Path, model: str = "llama-3.1-8b-instant"):
        self.log_path = log_path
        self.model = model
        self._lock = Lock()
        self._session_totals: dict[str, dict] = {}

        # Crear directorio si no existe
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log.info(f"[TOKEN-LOG] Logging a: {self.log_path}")

    def _calculate_cost(self, tokens_in: int, tokens_out: int) -> float:
        """Estima el costo en USD basado en el modelo activo."""
        pricing = GROQ_PRICING.get(self.model, GROQ_PRICING["default"])
        cost_in = (tokens_in / 1_000_000) * pricing["input"]
        cost_out = (tokens_out / 1_000_000) * pricing["output"]
        return round(cost_in + cost_out, 8)

    def log(
        self,
        session_id: str,
        route: str,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
        from_cache: bool = False,
    ):
        """
        Registra un turno de conversación.

        Args:
            session_id: Identificador de la sesión
            route: Ruta usada ('rag', 'mcp', 'human_handoff', 'reject')
            tokens_in: Tokens de entrada al LLM (0 si viene de caché)
            tokens_out: Tokens de salida del LLM (0 si viene de caché)
            latency_ms: Latencia total del turno en milisegundos
            from_cache: True si la respuesta vino del caché
        """
        cost = self._calculate_cost(tokens_in, tokens_out)

        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session": session_id,
            "model": self.model,
            "route": route,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost,
            "latency_ms": round(latency_ms, 1),
            "from_cache": from_cache,
        }

        # Actualizar totales por sesión (en memoria)
        if session_id not in self._session_totals:
            self._session_totals[session_id] = {
                "turns": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0
            }
        totals = self._session_totals[session_id]
        totals["turns"] += 1
        totals["tokens_in"] += tokens_in
        totals["tokens_out"] += tokens_out
        totals["cost_usd"] = round(totals["cost_usd"] + cost, 8)

        # Escribir al archivo JSONL (thread-safe)
        with self._lock:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as exc:
                log.error(f"[TOKEN-LOG-ERROR] No se pudo escribir: {exc}")

        # Log en consola para monitoreo en tiempo real
        cache_tag = "[CACHE]" if from_cache else ""
        log.info(
            f"[TOKENS] {cache_tag} session={session_id} route={route} "
            f"in={tokens_in} out={tokens_out} cost=${cost:.6f} latency={latency_ms:.0f}ms"
        )

    def session_summary(self, session_id: str) -> dict:
        """Retorna resumen de consumo para una sesión."""
        return self._session_totals.get(session_id, {
            "turns": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0
        })

    def global_summary(self) -> dict:
        """Agrega totales de todas las sesiones activas."""
        total_turns = sum(s["turns"] for s in self._session_totals.values())
        total_cost = sum(s["cost_usd"] for s in self._session_totals.values())
        total_in = sum(s["tokens_in"] for s in self._session_totals.values())
        total_out = sum(s["tokens_out"] for s in self._session_totals.values())
        return {
            "active_sessions": len(self._session_totals),
            "total_turns": total_turns,
            "total_tokens_in": total_in,
            "total_tokens_out": total_out,
            "total_cost_usd": round(total_cost, 6),
            "avg_cost_per_turn": round(total_cost / max(total_turns, 1), 8),
        }
