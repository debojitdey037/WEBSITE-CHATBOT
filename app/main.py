"""FastAPI web server for the RAG Chatbot website."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.rag import RAGPipeline, pipeline as default_pipeline

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class TextIngestRequest(BaseModel):
    """Payload for adding raw text to the knowledge base."""

    title: str = Field(..., min_length=1, max_length=160)
    content: str = Field(..., min_length=1)


class ChatTurn(BaseModel):
    """Single message in conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Payload for asking a question against indexed documents."""

    question: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=10)


def create_app(rag_pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="RAG Chatbot", version="1.0.0")
    rag = rag_pipeline or default_pipeline

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health() -> dict[str, object]:
        docs = rag.store.list_documents()
        return {
            "status": "ok",
            "provider": rag.cfg.active_provider(),
            "document_count": len(docs),
            "chunk_count": sum(d.chunk_count for d in docs),
        }

    @app.get("/api/documents")
    def list_documents() -> dict[str, object]:
        docs = rag.store.list_documents()
        return {
            "documents": [
                {
                    "id": d.id,
                    "title": d.title,
                    "source_type": d.source_type,
                    "char_count": d.char_count,
                    "chunk_count": d.chunk_count,
                    "created_at": d.created_at,
                }
                for d in docs
            ]
        }

    @app.post("/api/documents/upload")
    async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
        filename = file.filename or "uploaded.txt"
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            doc = rag.ingest_file(filename, content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "document": {
                "id": doc.id,
                "title": doc.title,
                "source_type": doc.source_type,
                "char_count": doc.char_count,
                "chunk_count": doc.chunk_count,
                "created_at": doc.created_at,
            }
        }

    @app.post("/api/documents/text")
    def add_text_document(payload: TextIngestRequest) -> dict[str, object]:
        try:
            doc = rag.ingest_text(
                title=payload.title.strip(),
                text=payload.content.strip(),
                source_type="text",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "document": {
                "id": doc.id,
                "title": doc.title,
                "source_type": doc.source_type,
                "char_count": doc.char_count,
                "chunk_count": doc.chunk_count,
                "created_at": doc.created_at,
            }
        }

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, str]:
        if not rag.store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"status": "deleted", "id": doc_id}

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> dict[str, object]:
        history = [turn.model_dump() for turn in payload.history]
        try:
            return rag.answer(
                question=payload.question.strip(),
                history=history,
                top_k=payload.top_k,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
