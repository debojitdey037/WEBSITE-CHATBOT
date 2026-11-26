"""Tests for the RAG pipeline and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.rag import RAGPipeline, VectorStore, chunk_text, extract_text_from_bytes


def make_test_client(tmp_path: Path) -> TestClient:
    """Create a TestClient backed by an isolated temporary data directory."""
    cfg = Settings(
        rag_provider="local",
        openai_api_key="",
        gemini_api_key="",
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        data_dir=tmp_path,
    )
    rag = RAGPipeline(cfg=cfg)
    app = create_app(rag_pipeline=rag)
    return TestClient(app)


def test_chunk_text_splits_with_overlap() -> None:
    text = " ".join(f"Sentence number {i} explains RAG retrieval." for i in range(25))
    chunks = chunk_text(text, chunk_size=180, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 185 for c in chunks)


def test_extract_text_rejects_unsupported_extension() -> None:
    try:
        extract_text_from_bytes("archive.zip", b"123")
        assert False, "Expected ValueError for unsupported file extension"
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)


def test_vector_store_persistence_and_search(tmp_path: Path) -> None:
    store = VectorStore(tmp_path)
    doc = store.add_document(
        title="Policy",
        text=(
            "Employees receive 20 days of paid annual leave. "
            "Remote work is allowed up to 3 days per week."
        ),
        source_type="text",
        chunk_size=500,
        chunk_overlap=50,
    )
    assert doc.chunk_count == 1

    reloaded = VectorStore(tmp_path)
    assert len(reloaded.list_documents()) == 1
    hits = reloaded.search("How many days of paid annual leave?", top_k=1)
    assert len(hits) == 1
    assert "20 days" in hits[0].chunk.text
    assert hits[0].score > 0


def test_api_ingest_chat_and_delete_flow(tmp_path: Path) -> None:
    client = make_test_client(tmp_path)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["provider"] == "local"
    assert health.json()["document_count"] == 0

    ingest = client.post(
        "/api/documents/text",
        json={
            "title": "Handbook",
            "content": "The office Wi-Fi network is CorpNet and rotates passwords monthly.",
        },
    )
    assert ingest.status_code == 200
    doc_id = ingest.json()["document"]["id"]

    upload = client.post(
        "/api/documents/upload",
        files={"file": ("notes.md", b"# Deployment\nUse uvicorn app.main:app to run.", "text/markdown")},
    )
    assert upload.status_code == 200

    chat = client.post(
        "/api/chat",
        json={"question": "What is the office Wi-Fi network?"},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert "CorpNet" in body["answer"]
    assert len(body["sources"]) >= 1

    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.get("/api/health").json()["document_count"] == 1
