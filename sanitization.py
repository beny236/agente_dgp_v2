"""
sanitization.py — Sanitización de Entradas y Salidas
======================================================
Limpia y valida texto del usuario antes de procesarlo
y texto del LLM antes de devolverlo al usuario.
"""

import html
import re
from typing import Optional


def sanitizar_entrada(pregunta: str, max_length: int = 500) -> str:
    if not pregunta:
        return ""
    pregunta = pregunta[:max_length]
    pregunta = html.escape(pregunta)
    pregunta = re.sub(r"<script[^>]*>.*?</script>", "", pregunta, flags=re.IGNORECASE | re.DOTALL)
    pregunta = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", pregunta)  # Caracteres de control
    pregunta = " ".join(pregunta.split())
    return pregunta.strip()


def validar_entrada(pregunta: str) -> tuple[bool, Optional[str]]:
    if not pregunta or len(pregunta.strip()) < 3:
        return False, "La pregunta debe tener al menos 3 caracteres"
    if len(pregunta) > 500:
        return False, "La pregunta es demasiado larga (máx 500 caracteres)"
    palabras = pregunta.lower().split()
    if len(palabras) > 5 and len(set(palabras)) < len(palabras) * 0.3:
        return False, "La pregunta contiene demasiada repetición"
    return True, None


def limpiar_salida(texto: str) -> str:
    if not texto:
        return ""
    texto = re.sub(r" +", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    texto = texto.strip()
    if texto and texto[-1] not in ".!?":
        texto += "."
    return texto
