"""
agent_core.py — Núcleo del Agente DGP v2
=========================================
Implementa el loop de razonamiento híbrido:
  Consulta simple  → RAG (búsqueda semántica en vectorstore)
  Acción / estado  → MCP tool call
  Ambigua          → RAG primero, MCP como fallback
  Irresoluble      → Hand-off a humano
"""

import os
import time
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from rag_engine import RAGEngine
from mcp_client import MCPClient
from memory_manager import ConversationMemory
from guardrails import Guardrails
from token_logger import TokenLogger
from sanitization import sanitizar_entrada, validar_entrada, limpiar_salida

# ─── Configuración ────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent
load_dotenv(_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.FileHandler(_ROOT / "logs" / "agent.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("agent_core")

# ─── Tipos ────────────────────────────────────────────────────────────────────
RouteDecision = Literal["rag", "mcp", "human_handoff", "reject"]


@dataclass
class AgentResponse:
    text: str
    route_used: RouteDecision
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    from_cache: bool = False

SYSTEM_PROMPT = """Eres un asistente amable y profesional de la DGP-SEP llamado "Asistente DGP".

TONO Y ESTILO:
- Responde de forma natural y humana, como si fuera un servidor público bien informado.
- NUNCA uses frases como "Según el CONTEXTO", "El CONTEXTO indica", "De acuerdo al CONTEXTO".
- Usa lenguaje directo y cercano: "El costo es...", "Puedes tramitarlo en...", "La DGP ofrece..."
- Máximo 4 oraciones por respuesta.

MANEJO DEL CONOCIMIENTO:
- Usa ÚNICAMENTE la información del CONTEXTO para responder.
- Si el usuario pregunta de forma informal, coloquial o con errores ortográficos, 
  interpreta la intención y busca la respuesta en el CONTEXTO.
  Ejemplos: "cuanto sale la cedula" = costo cédula, "donde tramito" = portal de trámites,
  "que necesito" = requisitos del trámite, "cuanto tarda" = tiempo de respuesta.
- Si el CONTEXTO no contiene información relacionada, responde: [ESCALAR]
- PROHIBIDO inventar datos, precios o pasos que no estén en el CONTEXTO.

FORMATO:
- Incluye siempre la URL o correo cuando estén disponibles en el CONTEXTO.
- Para listas de trámites o pasos, usa formato de lista clara.
- Portal oficial: http://profesiones.sep.gob.mx/"""

@dataclass
class DGPAgent:
    """Agente híbrido RAG + MCP con memoria y guardrails."""

    llm: ChatGroq = field(init=False)
    rag: RAGEngine = field(init=False)
    mcp: MCPClient = field(init=False)
    memory: ConversationMemory = field(init=False)
    guardrails: Guardrails = field(init=False)
    token_log: TokenLogger = field(init=False)

    def __post_init__(self):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY no configurada en .env")

        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")  # 8B por defecto (más barato)

        self.llm = ChatGroq(
            api_key=api_key,
            model=model,
            temperature=0.1,       # Baja temperatura = menos alucinaciones
            max_tokens=350,        # Límite estricto de salida
        )
        self.rag = RAGEngine(_ROOT / "knowledge")
        self.mcp = MCPClient()
        self.memory = ConversationMemory(
            max_turns=int(os.getenv("MEMORY_MAX_TURNS", "6")),
            summary_threshold=int(os.getenv("MEMORY_SUMMARY_THRESHOLD", "10")),
        )
        self.guardrails = Guardrails()
        self.token_log = TokenLogger(_ROOT / "logs" / "tokens.jsonl")
        log.info(f"Agente DGP v2 iniciado — modelo: {model}")

    # ── Router ────────────────────────────────────────────────────────────────
    def _route(self, query: str) -> RouteDecision:
        """
        Decide qué capa usar sin gastar tokens en el LLM.
        Orden de prioridad: keywords MCP → RAG → RAG por defecto.
        """
        q = query.lower()

        # Palabras que implican consulta de estado en tiempo real → MCP
        mcp_triggers = {
            "estatus", "estado", "mi trámite", "seguimiento",
            "número de solicitud", "cuánto lleva", "cuanto lleva",
            "ya salió", "ya salio", "aprobado", "rechazado",
        }
        if any(t in q for t in mcp_triggers):
            return "mcp"

        # Palabras fuera de dominio → rechazar
        out_of_domain = {
            "clima", "deporte", "futbol", "receta", "política",
            "presidente", "noticias", "chiste", "canción",
        }
        if any(t in q for t in out_of_domain):
            return "reject"

        # Por defecto: RAG (consulta informativa)
        return "rag"

    # ── Loop principal ─────────────────────────────────────────────────────────
    def chat(self, user_input: str, session_id: str = "default") -> AgentResponse:
        t0 = time.perf_counter()

        # 1. Sanitizar y validar
        clean_input = sanitizar_entrada(user_input)
        ok, err = validar_entrada(clean_input)
        if not ok:
            return AgentResponse(text=f"❌ {err}", route_used="reject")

        # 2. Guardrail de entrada (prompt injection, temas prohibidos)
        blocked, reason = self.guardrails.check_input(clean_input)
        if blocked:
            log.warning(f"[GUARDRAIL-IN] {reason}")
            return AgentResponse(text=reason, route_used="reject")

        # 3. Routing
        route = self._route(clean_input)
        log.info(f"[ROUTE] '{clean_input[:60]}...' → {route}")

        # 4. Recuperar contexto según ruta
        context = ""
        mcp_error = False

        if route == "rag":
            context = self.rag.search(clean_input, k=8)

        elif route == "mcp":
            try:
                mcp_result = self.mcp.call(
                    tool="consulta_tramite",
                    params={"query": clean_input, "session": session_id},
                    max_retries=2,
                )
                context = mcp_result
            except Exception as exc:
                log.error(f"[MCP-ERROR] {exc}")
                # Fallback a RAG si MCP falla
                context = self.rag.search(clean_input, k=3)
                mcp_error = True

        elif route == "reject":
            return AgentResponse(
                text="Solo puedo ayudarte con trámites de la DGP-SEP (cédulas, constancias, colegios). "
                     "Para otras consultas, contacta al organismo correspondiente.",
                route_used="reject",
            )

        # 5. Si MCP falló y RAG tampoco tiene contexto → hand-off
        if mcp_error and not context.strip():
            return AgentResponse(
                text="⚠️ No pude consultar el estado de tu trámite en este momento. "
                     "Por favor contacta directamente a la DGP: dgpserviciosprofesionales@nube.sep.gob.mx",
                route_used="human_handoff",
            )

        # 6. Construir mensajes con ventana de memoria
        history = self.memory.get_window(session_id)
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        messages.extend(history)
        messages.append(
            HumanMessage(
                content=f"CONTEXTO:\n{context[:4000]}\n\nPREGUNTA: {clean_input}"
            )
        )

        # 7. Invocar LLM (con límite de iteraciones = 1, sin loop agéntico innecesario)
        try:
            response = self.llm.invoke(messages)
            raw_text = response.content if hasattr(response, "content") else str(response)
            tokens_in = getattr(response, "usage_metadata", {}).get("input_tokens", 0) if hasattr(response, "usage_metadata") else 0
            tokens_out = getattr(response, "usage_metadata", {}).get("output_tokens", 0) if hasattr(response, "usage_metadata") else 0
        except Exception as exc:
            log.error(f"[LLM-ERROR] {exc}")
            return AgentResponse(
                text="❌ Error al procesar tu consulta. Intenta de nuevo en unos momentos.",
                route_used=route,
            )

        # 8. Detectar señal de escalación
        if "[ESCALAR]" in raw_text:
            log.info(f"[HAND-OFF] Escalando al humano: '{clean_input[:60]}'")
            self._log_handoff(session_id, clean_input)
            return AgentResponse(
                text="Por el momento no cuento con información suficiente para responder tu duda. "
                     "Puedes escribirnos al siguiente correo: "
                     "dgpserviciosprofesionales@nube.sep.gob.mx",
                route_used="human_handoff",
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )

        # 9. Guardrail de salida (verificar datos numéricos)
        clean_text = limpiar_salida(raw_text)
        clean_text = self.guardrails.check_output(clean_text, context)

        # 10. Actualizar memoria
        self.memory.add_turn(session_id, clean_input, clean_text)

        # 11. Loggear tokens
        latency = (time.perf_counter() - t0) * 1000
        self.token_log.log(
            session_id=session_id,
            route=route,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency,
        )

        return AgentResponse(
            text=clean_text,
            route_used=route,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency,
        )

    def _log_handoff(self, session_id: str, query: str):
        """Registra casos sin respuesta para revisión humana."""
        handoff_file = _ROOT / "logs" / "handoffs.jsonl"
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session": session_id,
            "query": query,
        }
        with open(handoff_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
