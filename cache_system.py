"""
cache_system.py — Caché de Respuestas con TTL
==============================================
Caché en disco con expiración por tiempo.
Guarda dict completos (respuesta + metadata) para evitar recálculos.
"""

import json
import hashlib
import time
import logging
from pathlib import Path

log = logging.getLogger("cache_system")


class SimpleCache:
    def __init__(self, ttl_seconds: int = 3600, cache_file: str = "response_cache.json"):
        self.cache: dict = {}
        self.ttl = ttl_seconds
        self.cache_file = Path(cache_file)
        self._load()

    def _load(self):
        if self.cache_file.exists():
            try:
                data = json.loads(self.cache_file.read_text(encoding="utf-8"))
                now = time.time()
                self.cache = {k: v for k, v in data.items() if v.get("expires_at", 0) > now}
                if self.cache:
                    log.info(f"✓ Caché cargado: {len(self.cache)} entradas válidas")
            except Exception as e:
                log.warning(f"No se pudo cargar caché: {e}")
                self.cache = {}

    def _save(self):
        try:
            self.cache_file.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            log.warning(f"No se pudo guardar caché: {e}")

    def _key(self, text: str) -> str:
        return hashlib.md5(text.lower().strip().encode()).hexdigest()

    def get(self, pregunta: str) -> dict | None:
        key = self._key(pregunta)
        entry = self.cache.get(key)
        if not entry:
            return None
        if entry.get("expires_at", 0) < time.time():
            del self.cache[key]
            self._save()
            return None
        log.info("✓ CACHE HIT")
        return entry.get("value")

    def set(self, pregunta: str, value: dict):
        key = self._key(pregunta)
        self.cache[key] = {
            "value": value,
            "expires_at": time.time() + self.ttl,
            "created_at": time.time(),
        }
        self._save()

    def clear(self):
        self.cache = {}
        self._save()
        log.info("Caché limpiado")
