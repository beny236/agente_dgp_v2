"""
mcp_client.py — Cliente MCP (Model Context Protocol)
=====================================================
Gestiona llamadas a herramientas externas (APIs, base de datos)
mediante el protocolo MCP estándar.

Incluye:
- Reintentos con backoff exponencial
- Circuit breaker (no martillar un servicio caído)
- Timeout configurable por herramienta
- Estructura extensible: agrega nuevas tools sin tocar el agente
"""

import os
import time
import logging
import json
from dataclasses import dataclass, field
from typing import Any

import requests

log = logging.getLogger("mcp_client")

# ─── Configuración de herramientas disponibles ────────────────────────────────
# Cada entrada define cómo se llama a la herramienta externa.
# En producción, estos URLs vendrían de variables de entorno.

TOOL_CONFIG: dict[str, dict] = {
    "consulta_tramite": {
        "url": os.getenv("MCP_TRAMITE_URL", "http://localhost:9000/mcp/tramite"),
        "timeout": 5,
        "description": "Consulta el estado de un trámite activo por número de solicitud o CURP.",
    },
    "buscar_profesionista": {
        "url": os.getenv("MCP_PROFESIONISTA_URL", "http://localhost:9000/mcp/profesionista"),
        "timeout": 5,
        "description": "Busca a un profesionista en el Registro Nacional por CURP o cédula.",
    },
    "verificar_institucion": {
        "url": os.getenv("MCP_INSTITUCION_URL", "http://localhost:9000/mcp/institucion"),
        "timeout": 5,
        "description": "Verifica si una institución educativa está registrada en la DGP.",
    },
}


@dataclass
class CircuitBreaker:
    """
    Circuit breaker sencillo por herramienta.
    Después de `max_failures` fallos consecutivos,
    bloquea llamadas por `cooldown_seconds`.
    """
    max_failures: int = 3
    cooldown_seconds: int = 30
    _failures: dict = field(default_factory=dict)
    _open_until: dict = field(default_factory=dict)

    def is_open(self, tool: str) -> bool:
        open_until = self._open_until.get(tool, 0)
        if time.time() < open_until:
            return True
        return False

    def record_success(self, tool: str):
        self._failures[tool] = 0
        self._open_until.pop(tool, None)

    def record_failure(self, tool: str):
        count = self._failures.get(tool, 0) + 1
        self._failures[tool] = count
        if count >= self.max_failures:
            self._open_until[tool] = time.time() + self.cooldown_seconds
            log.warning(f"[CIRCUIT-BREAKER] Tool '{tool}' abierto por {self.cooldown_seconds}s")


class MCPClient:
    """
    Cliente MCP que soporta múltiples herramientas con reintentos y circuit breaker.
    
    Uso:
        mcp = MCPClient()
        result = mcp.call("consulta_tramite", {"query": "...", "session": "abc"})
    """

    def __init__(self):
        self._breaker = CircuitBreaker(
            max_failures=int(os.getenv("MCP_MAX_FAILURES", "3")),
            cooldown_seconds=int(os.getenv("MCP_COOLDOWN_SECS", "30")),
        )
        self._session = requests.Session()
        self._session.headers.update({
            "Content-Type": "application/json",
            "X-MCP-Version": "1.0",
            "X-Agent-ID": "dgp-agent-v2",
        })
        # Autenticación MCP (si aplica)
        mcp_token = os.getenv("MCP_AUTH_TOKEN", "")
        if mcp_token:
            self._session.headers["Authorization"] = f"Bearer {mcp_token}"

    def call(
        self,
        tool: str,
        params: dict[str, Any],
        max_retries: int = 2,
    ) -> str:
        """
        Llama a una herramienta MCP con reintentos y circuit breaker.

        Args:
            tool: Nombre de la herramienta (debe estar en TOOL_CONFIG)
            params: Parámetros para la herramienta
            max_retries: Intentos máximos antes de fallar

        Returns:
            Resultado como string formateado para el LLM

        Raises:
            RuntimeError: Si la herramienta no existe, el circuit está abierto,
                         o todos los reintentos fallaron
        """
        if tool not in TOOL_CONFIG:
            raise ValueError(f"Herramienta MCP desconocida: '{tool}'. Disponibles: {list(TOOL_CONFIG.keys())}")

        if self._breaker.is_open(tool):
            raise RuntimeError(f"Circuit breaker abierto para '{tool}' — servicio temporalmente no disponible")

        config = TOOL_CONFIG[tool]
        url = config["url"]
        timeout = config["timeout"]

        # Estructura del payload MCP estándar
        payload = {
            "tool": tool,
            "version": "1.0",
            "params": params,
        }

        last_exc: Exception | None = None

        for attempt in range(1, max_retries + 1):
            try:
                log.info(f"[MCP] Llamando '{tool}' (intento {attempt}/{max_retries})")
                resp = self._session.post(url, json=payload, timeout=timeout)
                resp.raise_for_status()

                data = resp.json()
                self._breaker.record_success(tool)

                # Parsear respuesta MCP estándar
                return self._format_result(tool, data)

            except requests.exceptions.Timeout:
                last_exc = TimeoutError(f"Timeout en '{tool}' después de {timeout}s")
                log.warning(f"[MCP-TIMEOUT] {last_exc}")

            except requests.exceptions.ConnectionError:
                last_exc = ConnectionError(f"No se pudo conectar a '{tool}' en {url}")
                log.warning(f"[MCP-CONN-ERROR] {last_exc}")

            except requests.exceptions.HTTPError as e:
                last_exc = RuntimeError(f"HTTP {e.response.status_code} desde '{tool}'")
                log.warning(f"[MCP-HTTP-ERROR] {last_exc}")

            except Exception as e:
                last_exc = e
                log.error(f"[MCP-UNKNOWN-ERROR] {e}")

            # Backoff exponencial entre reintentos
            if attempt < max_retries:
                backoff = 0.5 * (2 ** (attempt - 1))
                log.info(f"[MCP] Esperando {backoff}s antes del siguiente intento...")
                time.sleep(backoff)

        # Todos los intentos fallaron
        self._breaker.record_failure(tool)
        raise RuntimeError(f"MCP '{tool}' falló tras {max_retries} intentos: {last_exc}")

    def _format_result(self, tool: str, data: dict) -> str:
        """
        Convierte la respuesta JSON del servidor MCP en texto legible para el LLM.
        Formato estándar MCP: { "status": "ok", "result": {...} }
        """
        if data.get("status") != "ok":
            error_msg = data.get("error", "Error desconocido")
            log.warning(f"[MCP-RESULT-ERROR] {tool}: {error_msg}")
            return f"[MCP] Error al consultar {tool}: {error_msg}"

        result = data.get("result", {})

        # Formateo específico por herramienta
        if tool == "consulta_tramite":
            return (
                f"Estado del trámite: {result.get('status', 'N/A')}\n"
                f"Tipo: {result.get('tipo', 'N/A')}\n"
                f"Fecha de solicitud: {result.get('fecha_solicitud', 'N/A')}\n"
                f"Días hábiles restantes: {result.get('dias_habiles', 'N/A')}\n"
                f"Observaciones: {result.get('observaciones', 'Sin observaciones')}"
            )

        if tool == "buscar_profesionista":
            return (
                f"Profesionista encontrado: {result.get('nombre', 'N/A')}\n"
                f"Cédula: {result.get('cedula', 'N/A')}\n"
                f"Carrera: {result.get('carrera', 'N/A')}\n"
                f"Institución: {result.get('institucion', 'N/A')}\n"
                f"Estado cédula: {result.get('estado_cedula', 'N/A')}"
            )

        if tool == "verificar_institucion":
            return (
                f"Institución: {result.get('nombre', 'N/A')}\n"
                f"Registro DGP: {result.get('registro', 'N/A')}\n"
                f"Estado: {result.get('estado', 'N/A')}\n"
                f"Fecha registro: {result.get('fecha_registro', 'N/A')}"
            )

        # Fallback: serializar el resultado completo
        return f"[MCP:{tool}]\n{json.dumps(result, ensure_ascii=False, indent=2)}"

    def list_tools(self) -> list[dict]:
        """Devuelve el catálogo de herramientas disponibles."""
        return [
            {"name": name, "description": cfg["description"], "url": cfg["url"]}
            for name, cfg in TOOL_CONFIG.items()
        ]
