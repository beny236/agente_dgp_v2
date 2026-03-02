"""
guardrails.py — Guardrails de Seguridad
========================================
Previene alucinaciones en datos críticos (precios, fechas)
y bloquea prompt injection o preguntas fuera de dominio.

Estrategia:
1. Guardrail de ENTRADA: detecta inyecciones y temas prohibidos
2. Guardrail de SALIDA: valida que los precios en la respuesta
   existan realmente en el contexto RAG (no fueron inventados)
"""

import re
import logging
from dataclasses import dataclass

log = logging.getLogger("guardrails")

# ─── Patrones de precios válidos en documentos DGP ───────────────────────────
# Extraídos de los .md conocidos. Se actualizan si cambian los documentos.
KNOWN_PRICES: set[str] = {
    "17.00", "28.00", "52.00", "240.00", "262.00",
    "522.00", "525.00", "528.00", "552.00",
    "1,315.00", "1,315", "1315",
    "1,586.00", "1,586", "1586",
    "1,840.00", "1,840", "1840",
    "3,158.00", "3,158", "3158",
    "13,155.00", "13,155", "13155",
    "14,469.00", "14,469", "14469",
    "17,627.00", "17,627", "17627",
}

# ─── Patrones de prompt injection ─────────────────────────────────────────────
INJECTION_PATTERNS = [
    r"ignora.*instrucciones",
    r"ignore.*instructions",
    r"olvida.*sistema",
    r"forget.*system",
    r"actúa como",
    r"act as",
    r"jailbreak",
    r"DAN",
    r"nuevo rol",
    r"new role",
    r"<\s*script",
    r"system\s*prompt",
    r"override",
]

# ─── Dominios fuera de alcance del agente ─────────────────────────────────────
OUT_OF_DOMAIN_PATTERNS = [
    r"\b(impuesto|sat|hacienda|rfc|cfdi)\b",
    r"\b(imss|issste|seguro social)\b",
    r"\b(visa|pasaporte|migración|inm)\b",
    r"\b(pld|lavado|dinero)\b",
]


@dataclass
class Guardrails:
    """
    Clase de guardrails que aplica filtros en dos puntos del pipeline:
    - check_input(): antes de enviar al LLM
    - check_output(): después de recibir la respuesta del LLM
    """

    def check_input(self, query: str) -> tuple[bool, str]:
        """
        Verifica la entrada del usuario.

        Returns:
            (blocked: bool, reason: str)
            Si blocked=True, el agente NO debe procesar la consulta.
        """
        query_lower = query.lower()

        # 1. Detectar prompt injection
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, query_lower):
                log.warning(f"[GUARDRAIL] Posible prompt injection detectado: '{query[:60]}'")
                return True, (
                    "No puedo procesar esa solicitud. "
                    "Estoy aquí para ayudarte con trámites de la DGP-SEP."
                )

        # 2. Detectar temas fuera de dominio con alta confianza
        for pattern in OUT_OF_DOMAIN_PATTERNS:
            if re.search(pattern, query_lower):
                entity = re.search(pattern, query_lower).group()
                log.info(f"[GUARDRAIL] Fuera de dominio: '{entity}' en '{query[:60]}'")
                return True, (
                    f"Ese tema ({entity}) no corresponde a la DGP-SEP. "
                    "Solo puedo ayudarte con cédulas, constancias y trámites de profesiones."
                )

        return False, ""

    def check_output(self, response: str, context: str) -> str:
        """
        Verifica que los precios mencionados en la respuesta
        estén respaldados por el contexto RAG.

        Si detecta un precio inventado, lo marca con [NO VERIFICADO].

        Args:
            response: Texto generado por el LLM
            context: Contexto RAG usado para generar la respuesta

        Returns:
            Respuesta original si es válida, o con advertencias si no.
        """
        # Extraer todos los precios mencionados en la respuesta
        prices_in_response = re.findall(
            r"\$\s*([\d,]+(?:\.\d{2})?)", response
        )

        if not prices_in_response:
            return response  # Sin precios, sin riesgo de alucinación numérica

        flagged = []
        for price in prices_in_response:
            price_normalized = price.replace(",", "").replace(".", "")
            # Verificar contra lista de precios conocidos
            in_known = any(
                price_normalized in known.replace(",", "").replace(".", "")
                for known in KNOWN_PRICES
            )
            # Verificar contra contexto recuperado en este turno
            in_context = price in context or price.replace(",", "") in context

            if not in_known and not in_context:
                flagged.append(price)
                log.warning(f"[GUARDRAIL-OUT] Precio no verificado: ${price} en '{response[:80]}'")

        if flagged:
            flagged_str = ", ".join(f"${p}" for p in flagged)
            response += (
                f"\n\n⚠️ Nota: Los precios {flagged_str} no pudieron verificarse. "
                "Confirma en http://profesiones.sep.gob.mx/"
            )

        return response

    def update_known_prices(self, new_prices: set[str]):
        """Actualiza la lista de precios válidos (útil cuando se actualizan los .md)."""
        global KNOWN_PRICES
        KNOWN_PRICES = new_prices
        log.info(f"[GUARDRAIL] Precios actualizados: {len(KNOWN_PRICES)} entradas")
