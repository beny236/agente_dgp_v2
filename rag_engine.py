import logging
from pathlib import Path
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


log = logging.getLogger("rag_engine")

# Modelo ligero y rápido (~50MB), sin GPU requerida
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_DIR = "./chroma_db_v2"


class RAGEngine:
    """
    Motor RAG con:
    - Persistencia en disco (reconstrucción solo si los .md cambian)
    - Búsqueda semántica con score threshold para evitar contexto irrelevante
    - Cache de embeddings del modelo
    """

    def __init__(self, knowledge_dir: Path):
        self.knowledge_dir = knowledge_dir
        self._vectorstore: Chroma | None = None
        self._embeddings = self._load_embeddings()
        self._init_store()

    def _load_embeddings(self) -> HuggingFaceEmbeddings:
        log.info("Cargando modelo de embeddings...")
        return HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )

    def _needs_rebuild(self, chroma_path: Path) -> bool:
        """Reconstruye el índice si los .md son más nuevos que el vectorstore."""
        if not chroma_path.exists():
            return True
        chroma_mtime = max(
            (f.stat().st_mtime for f in chroma_path.rglob("*") if f.is_file()),
            default=0,
        )
        md_mtime = max(
            (f.stat().st_mtime for f in self.knowledge_dir.glob("*.md")),
            default=0,
        )
        return md_mtime > chroma_mtime

    def _init_store(self):
        chroma_path = Path(CHROMA_DIR)

        if not self._needs_rebuild(chroma_path):
            log.info("✓ Vectorstore existente y actualizado — cargando desde disco")
            self._vectorstore = Chroma(
                persist_directory=str(chroma_path),
                embedding_function=self._embeddings,
            )
            count = self._vectorstore._collection.count()
            log.info(f"  → {count} chunks indexados")
            return

        log.info(" Reconstruyendo vectorstore (documentos modificados)...")
        docs = self._load_documents()
        chunks = self._chunk_documents(docs)
        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self._embeddings,
            persist_directory=str(chroma_path),
        )
        log.info(f" Vectorstore creado: {len(chunks)} chunks")

    def _load_documents(self) -> list[Document]:
        docs = []
        for md_file in sorted(self.knowledge_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            docs.append(Document(
                page_content=text,
                metadata={
                    "source": md_file.name,
                    "topic": md_file.stem,
                },
            ))
            log.info(f"   Cargado: {md_file.name} ({len(text)} chars)")
        if not docs:
            raise FileNotFoundError(f"No se encontraron archivos .md en {self.knowledge_dir}")
        return docs

    def _chunk_documents(self, docs: list[Document]) -> list[Document]:
        """
        Chunks optimizados para Q&A:
        - chunk_size=400: suficiente para una sección de precios o un trámite
        - chunk_overlap=60: preserva contexto entre secciones
        - Separadores jerárquicos: primero por secciones Markdown, luego por líneas
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=150,
            separators=["\n## ", "\n### ", "\n- ", "\n\n", "\n", " "],
        )
        chunks = splitter.split_documents(docs)
        # Preservar metadata en cada chunk
        for chunk in chunks:
            chunk.metadata["char_count"] = len(chunk.page_content)
        return chunks

    def search(self, query: str, k: int = 3, score_threshold: float = 0.15) -> str:
        """
        Búsqueda semántica con filtro de relevancia.

        Args:
            query: Pregunta del usuario (ya sanitizada)
            k: Número máximo de chunks a recuperar
            score_threshold: Mínima similitud coseno (0-1). Chunks por debajo
                             se descartan para evitar contexto ruido.

        Returns:
            Contexto formateado como texto, o string vacío si no hay matches.
        """
        if not self._vectorstore:
            log.error("Vectorstore no inicializado")
            return ""

        try:
            # similarity_search_with_relevance_scores devuelve (doc, score)
            results = self._vectorstore.similarity_search_with_relevance_scores(
                query, k=k
            )
        except Exception as exc:
            log.error(f"[RAG-SEARCH-ERROR] {exc}")
            return ""

        # Filtrar por threshold de relevancia
        relevant = [(doc, score) for doc, score in results if score >= score_threshold]

        if not relevant:
            log.info(f"[RAG] Sin resultados relevantes (threshold={score_threshold}) para: '{query[:50]}'")
            return ""

        log.info(f"[RAG] {len(relevant)}/{k} chunks relevantes recuperados")

        # Formatear contexto
        parts = []
        for doc, score in relevant:
            source = doc.metadata.get("source", "?")
            parts.append(
                f"[{source} | relevancia={score:.2f}]\n{doc.page_content.strip()}"
            )

        return "\n\n---\n\n".join(parts)

    def rebuild(self):
        """Fuerza reconstrucción del vectorstore (útil tras actualizar .md)."""
        import shutil
        chroma_path = Path(CHROMA_DIR)
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
            log.info("Vectorstore eliminado para reconstrucción")
        self._init_store()
