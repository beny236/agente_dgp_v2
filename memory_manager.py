"""
memory_manager.py — Gestión de Memoria Conversacional
======================================================
Implementa ventana deslizante + resumen automático para controlar
el crecimiento infinito del contexto (y por ende, del costo en tokens).

Estrategia:
  - Mantiene las últimas N interacciones completas (window)
  - Cuando supera el threshold, resume las más antiguas con el LLM
  - El resumen reemplaza los turnos viejos: contexto comprimido
"""

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage

log = logging.getLogger("memory_manager")


@dataclass
class Turn:
    user: str
    assistant: str
    ts: float = field(default_factory=time.time)


@dataclass
class SessionMemory:
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""        # Resumen comprimido de turnos antiguos
    total_turns: int = 0     # Contador histórico (nunca se resetea)


class ConversationMemory:
    """
    Gestiona memoria por sesión con ventana deslizante.

    Parámetros:
        max_turns: Máximo de turnos completos en ventana (por defecto 6)
        summary_threshold: Cuando se supera este número de turnos,
                           se resume la mitad más antigua (por defecto 10)
    """

    def __init__(self, max_turns: int = 6, summary_threshold: int = 10):
        self.max_turns = max_turns
        self.summary_threshold = summary_threshold
        self._sessions: dict[str, SessionMemory] = defaultdict(SessionMemory)

    def add_turn(self, session_id: str, user: str, assistant: str):
        """Registra un nuevo turno de conversación."""
        session = self._sessions[session_id]
        session.turns.append(Turn(user=user, assistant=assistant))
        session.total_turns += 1
        log.debug(f"[MEMORY] Session '{session_id}': {len(session.turns)} turnos activos")

        # Aplicar ventana deslizante simple
        if len(session.turns) > self.max_turns:
            # Descarta el turno más antiguo (FIFO)
            dropped = session.turns.pop(0)
            log.debug(f"[MEMORY] Turno descartado: '{dropped.user[:40]}'")

    def get_window(self, session_id: str) -> list[BaseMessage]:
        """
        Devuelve el historial como lista de mensajes para LangChain.
        Incluye el resumen (si existe) como contexto previo.

        Returns:
            Lista de mensajes [HumanMessage, AIMessage, ...]
        """
        session = self._sessions[session_id]
        messages: list[BaseMessage] = []

        # Anteponer resumen de turnos anteriores si existe
        if session.summary:
            messages.append(
                SystemMessage(
                    content=f"[RESUMEN DE CONVERSACIÓN PREVIA]\n{session.summary}"
                )
            )

        # Agregar turnos de la ventana activa
        for turn in session.turns[-self.max_turns:]:
            messages.append(HumanMessage(content=turn.user))
            messages.append(AIMessage(content=turn.assistant))

        return messages

    def summarize_and_compress(self, session_id: str, llm) -> bool:
        """
        Comprime los turnos más antiguos en un resumen.
        Se llama externamente cuando total_turns supera summary_threshold.

        Args:
            llm: Instancia del LLM para generar el resumen
            
        Returns:
            True si se realizó compresión, False si no era necesario
        """
        session = self._sessions[session_id]
        if len(session.turns) < self.summary_threshold:
            return False

        # Tomar la primera mitad de turnos para resumir
        half = len(session.turns) // 2
        to_summarize = session.turns[:half]
        session.turns = session.turns[half:]  # Mantener la segunda mitad

        # Construir texto para resumir
        history_text = "\n".join(
            f"Usuario: {t.user}\nAsistente: {t.assistant}"
            for t in to_summarize
        )

        try:
            summary_prompt = (
                "Resume en máximo 3 oraciones los puntos clave de esta conversación "
                "sobre trámites DGP. Incluye solo información factual (costos, "
                "tipos de trámite, decisiones tomadas). Sin introducciones.\n\n"
                f"CONVERSACIÓN:\n{history_text}"
            )
            response = llm.invoke([HumanMessage(content=summary_prompt)])
            new_summary = response.content if hasattr(response, "content") else str(response)

            # Concatenar con resumen previo si existe
            if session.summary:
                session.summary = f"{session.summary} | {new_summary}"
            else:
                session.summary = new_summary

            log.info(f"[MEMORY] Session '{session_id}': {half} turnos comprimidos en resumen")
            return True

        except Exception as exc:
            log.error(f"[MEMORY-SUMMARY-ERROR] {exc}")
            # Si falla el resumen, solo descartamos los turnos viejos
            return False

    def clear(self, session_id: str):
        """Limpia la memoria de una sesión."""
        self._sessions.pop(session_id, None)
        log.info(f"[MEMORY] Sesión '{session_id}' limpiada")

    def stats(self, session_id: str) -> dict:
        """Retorna estadísticas de memoria para una sesión."""
        if session_id not in self._sessions:
            return {"turns": 0, "has_summary": False, "total_historical": 0}
        session = self._sessions[session_id]
        return {
            "turns_in_window": len(session.turns),
            "total_historical_turns": session.total_turns,
            "has_summary": bool(session.summary),
            "summary_chars": len(session.summary),
        }
