# Agente DGP-SEP v2 — RAG + MCP + Memoria Conversacional

Agente híbrido de atención ciudadana para la Dirección General de Profesiones (SEP).
Diseñado para **minimizar costo de tokens** manteniendo respuestas precisas.

---

## Arquitectura

```
Usuario
  │
  ▼
┌─────────────────────────────────────────────────────────┐
│                    API FastAPI (api.py)                  │
│  ┌──────────────┐   HIT    ┌─────────────────────────┐  │
│  │  Caché TTL   │◄────────►│  SimpleCache (disco)    │  │
│  └──────┬───────┘   MISS   └─────────────────────────┘  │
│         │                                                │
│  ┌──────▼───────────────────────────────────────────┐   │
│  │              Agent Core (agent_core.py)           │   │
│  │                                                   │   │
│  │  Sanitización → Guardrails-IN → ROUTER            │   │
│  │                                    │              │   │
│  │              ┌─────────────────────┤              │   │
│  │              │                     │              │   │
│  │        ┌─────▼──────┐    ┌────────▼───────┐      │   │
│  │        │  RAG Engine │    │   MCP Client   │      │   │
│  │        │ (semántico) │    │ (tiempo real)  │      │   │
│  │        └─────┬──────┘    └────────┬───────┘      │   │
│  │              │  Contexto           │  Datos live  │   │
│  │              └──────────┬──────────┘              │   │
│  │                         │                         │   │
│  │              ┌───────────▼──────────┐             │   │
│  │              │  Ventana de Memoria  │             │   │
│  │              │  (últimos N turnos)  │             │   │
│  │              └───────────┬──────────┘             │   │
│  │                          │                        │   │
│  │              ┌───────────▼──────────┐             │   │
│  │              │   Groq LLM (8B/70B)  │             │   │
│  │              └───────────┬──────────┘             │   │
│  │                          │                        │   │
│  │          Guardrails-OUT ─┤─ Token Logger          │   │
│  └──────────────────────────┼───────────────────────┘   │
└─────────────────────────────┼───────────────────────────┘
                              │
                         Respuesta
```

---

## Módulos

| Archivo | Responsabilidad |
|---|---|
| `agent_core.py` | Loop de razonamiento, router de consultas |
| `rag_engine.py` | Vectorstore ChromaDB, búsqueda semántica |
| `mcp_client.py` | Llamadas a herramientas externas vía MCP |
| `memory_manager.py` | Ventana de memoria + compresión automática |
| `guardrails.py` | Anti-alucinación, anti-injection |
| `token_logger.py` | Monitoreo de costos por turno |
| `cache_system.py` | Caché de respuestas con TTL en disco |
| `sanitization.py` | Limpieza de entradas y salidas |
| `api.py` | API FastAPI con endpoints de gestión |
| `main.py` | CLI interactivo |

---

## Instalación rápida

### Opción A — Python directo

```bash
# 1. Clonar / descomprimir el proyecto
cd agente_dgp_v2

# 2. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\Activate.ps1       # Windows PowerShell

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# Edita .env y agrega tu GROQ_API_KEY

# 5. Copiar documentos de conocimiento
# Coloca tus archivos .md en la carpeta knowledge/

# 6. Iniciar el servidor
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# 7. Probar en consola (opcional)
python main.py "¿Cuánto cuesta la cédula profesional?"
```

### Opción B — Docker Compose (recomendado para producción)

```bash
# 1. Configurar .env
cp .env.example .env
# Edita .env con tu GROQ_API_KEY

# 2. Construir e iniciar
docker compose up -d --build

# 3. Verificar
curl http://localhost:8000/health

# 4. Ver logs
docker compose logs -f agente-dgp
```

---

## Endpoints de la API

### `POST /api/consultar`
Consulta principal al agente.

**Request:**
```json
{
  "pregunta": "¿Cuánto cuesta la cédula profesional?",
  "session_id": "usuario-123",
  "use_cache": true
}
```

**Response:**
```json
{
  "respuesta": "La cédula profesional para licenciatura cuesta $1,840.00.",
  "session_id": "usuario-123",
  "route_used": "rag",
  "tokens_in": 847,
  "tokens_out": 48,
  "cost_usd": 0.00000466,
  "latency_ms": 1240,
  "from_cache": false
}
```

### `GET /health`
Estado del sistema + estadísticas de tokens.

### `GET /api/stats`
Métricas de consumo y costos acumulados.

### `POST /api/rag/rebuild`
Fuerza reconstrucción del vectorstore (úsalo después de actualizar archivos `.md`).

### `DELETE /api/cache`
Limpia el caché de respuestas.

### `GET /api/tools`
Lista las herramientas MCP disponibles.

---

## Lógica del Router

El agente decide la ruta sin gastar tokens en el LLM:

```
pregunta contiene "estatus", "mi trámite", "seguimiento" → MCP
pregunta contiene "clima", "deporte", "política"         → REJECT
cualquier otra pregunta informativa                       → RAG
```

Si MCP falla → fallback a RAG automáticamente.
Si RAG no encuentra contexto → señal [ESCALAR] → hand-off humano.

---

## Gestión de Memoria

La ventana deslizante mantiene los últimos **6 turnos** por defecto.
Cuando una sesión supera **10 turnos**, los más antiguos se comprimen
en un resumen de 2-3 oraciones que se antepone al contexto.

Configurable en `.env`:
```
MEMORY_MAX_TURNS=6
MEMORY_SUMMARY_THRESHOLD=10
```

---

## Monitoreo de Costos

Cada turno genera una línea en `logs/tokens.jsonl`:
```json
{
  "ts": "2025-01-15T14:30:22Z",
  "session": "usuario-123",
  "model": "llama-3.1-8b-instant",
  "route": "rag",
  "tokens_in": 847,
  "tokens_out": 48,
  "cost_usd": 0.00000466,
  "latency_ms": 1240,
  "from_cache": false
}
```

Consulta estadísticas en tiempo real:
```bash
curl http://localhost:8000/api/stats
```

---

## Comparativa de Costos vs v1

| Escenario | v1 (carga .md directo) | v2 (RAG semántico) | Ahorro |
|---|---|---|---|
| Tokens por consulta (promedio) | ~3,200 in | ~850 in | **73%** |
| Modelo usado | Llama 70B | Llama 8B | **8x más barato** |
| Cache hit | 0 tokens | 0 tokens | — |
| Costo estimado / 1000 consultas | ~$1.89 | ~$0.04 | **~97%** |

---

## Agregar herramientas MCP

En `mcp_client.py`, agrega tu herramienta al diccionario `TOOL_CONFIG`:

```python
TOOL_CONFIG["nueva_herramienta"] = {
    "url": os.getenv("MCP_NUEVA_URL", "http://mi-servicio/mcp/nueva"),
    "timeout": 5,
    "description": "Descripción de lo que hace esta herramienta.",
}
```

Luego actualiza el router en `agent_core.py`:
```python
if "palabra_clave" in query_lower:
    return "mcp"
```

---

## Actualizar conocimiento

1. Edita o agrega archivos `.md` en la carpeta `knowledge/`
2. Llama al endpoint de rebuild:
   ```bash
   curl -X POST http://localhost:8000/api/rag/rebuild
   ```
3. El vectorstore se reconstruye automáticamente. El agente detecta
   cambios comparando timestamps de los archivos vs el índice.

---

## Hand-off humano

Cuando el agente no puede responder, registra el caso en `logs/handoffs.jsonl`
y retorna el correo oficial: `dgpserviciosprofesionales@nube.sep.gob.mx`

Para integrar con un sistema de tickets, implementa un webhook en `agent_core.py`
dentro del método `_log_handoff()`.
