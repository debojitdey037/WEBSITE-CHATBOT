"""Core Retrieval-Augmented Generation (RAG) pipeline."""

from __future__ import annotations

import io
import json
import math
import re
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pypdf import PdfReader

from app.config import Settings, settings

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf", ".log", ".py"}

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if",
        "in", "into", "is", "it", "no", "not", "of", "on", "or", "such",
        "that", "the", "their", "then", "there", "these", "they", "this",
        "to", "was", "will", "with", "what", "when", "where", "who", "why",
        "how", "can", "could", "should", "would", "do", "does", "did", "have",
        "has", "had", "from", "about", "which", "you", "your", "i", "we", "our",
    }
)


@dataclass
class ChunkRecord:
    """A single indexed text chunk belonging to a document."""

    id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    text: str
    embedding: list[float] | None = None
    embedding_provider: str | None = None


@dataclass
class DocumentRecord:
    """Metadata for an indexed document."""

    id: str
    title: str
    source_type: str
    char_count: int
    chunk_count: int
    created_at: str


@dataclass
class SearchHit:
    """A retrieved chunk with its similarity score."""

    chunk: ChunkRecord
    score: float


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract plain text from uploaded file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {supported}")

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
    else:
        text = content.decode("utf-8", errors="replace")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"No readable text found in '{filename}'.")
    return cleaned


def chunk_text(
    text: str, chunk_size: int = 700, chunk_overlap: int = 120
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    if not normalized:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(chunk_overlap, chunk_size // 2))

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    total = len(normalized)

    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            window = normalized[start:end]
            # Prefer paragraph break, then sentence end, then whitespace
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("\n"),
            )
            if split_pos > chunk_size // 3:
                end = start + split_pos + 1
            else:
                ws_pos = window.rfind(" ")
                if ws_pos > chunk_size // 3:
                    end = start + ws_pos

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms excluding stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered or tokens


def _char_trigrams(text: str) -> set[str]:
    """Generate normalized character trigrams for fuzzy overlap scoring."""
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


class EmbeddingClient:
    """Computes dense embeddings when an API provider is configured."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg

    def embed_texts(self, texts: list[str], provider: str) -> list[list[float]] | None:
        """Return dense embeddings for texts, or None if using local sparse retrieval."""
        if not texts or provider in {"local", "ollama"}:
            return None
        if provider == "openai" and self.cfg.openai_api_key:
            return self._embed_openai(texts)
        if provider == "gemini" and self.cfg.gemini_api_key:
            return self._embed_gemini(texts)
        return None

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self.cfg.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.cfg.openai_embedding_model, "input": texts}
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()["data"]
            return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

    def _embed_gemini(self, texts: list[str]) -> list[list[float]]:
        model = self.cfg.gemini_embedding_model
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:batchEmbedContents?key={self.cfg.gemini_api_key}"
        )
        requests_payload = [
            {"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
            for t in texts
        ]
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json={"requests": requests_payload})
            resp.raise_for_status()
            return [item["values"] for item in resp.json()["embeddings"]]


class VectorStore:
    """Persistent local store for documents, chunks, and hybrid/vector retrieval."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.store_path = data_dir / "store.json"
        self._lock = threading.Lock()
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: list[ChunkRecord] = []
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            self.documents = {
                doc["id"]: DocumentRecord(**doc) for doc in raw.get("documents", [])
            }
            self.chunks = [ChunkRecord(**c) for c in raw.get("chunks", [])]
        except (json.JSONDecodeError, TypeError, KeyError):
            self.documents = {}
            self.chunks = []

    def _save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": [asdict(doc) for doc in self.documents.values()],
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        self.store_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add_document(
        self,
        title: str,
        text: str,
        source_type: str,
        chunk_size: int,
        chunk_overlap: int,
        embeddings: list[list[float]] | None = None,
        embedding_provider: str | None = None,
    ) -> DocumentRecord:
        """Index a document's chunks into the store and persist to disk."""
        pieces = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not pieces:
            raise ValueError("Document produced no indexable text chunks.")

        doc_id = uuid.uuid4().hex[:12]
        doc = DocumentRecord(
            id=doc_id,
            title=title,
            source_type=source_type,
            char_count=len(text),
            chunk_count=len(pieces),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        new_chunks: list[ChunkRecord] = []
        for idx, piece in enumerate(pieces):
            emb = embeddings[idx] if embeddings and idx < len(embeddings) else None
            new_chunks.append(
                ChunkRecord(
                    id=f"{doc_id}_{idx}",
                    doc_id=doc_id,
                    doc_title=title,
                    chunk_index=idx,
                    text=piece,
                    embedding=emb,
                    embedding_provider=embedding_provider if emb is not None else None,
                )
            )

        with self._lock:
            self.documents[doc_id] = doc
            self.chunks.extend(new_chunks)
            self._save()
        return doc

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and all of its chunks from the store."""
        with self._lock:
            if doc_id not in self.documents:
                return False
            del self.documents[doc_id]
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            self._save()
        return True

    def list_documents(self) -> list[DocumentRecord]:
        """Return documents ordered newest-first."""
        with self._lock:
            return sorted(
                self.documents.values(), key=lambda d: d.created_at, reverse=True
            )

    def search(
        self,
        query: str,
        top_k: int = 4,
        query_embedding: list[float] | None = None,
        embedding_provider: str | None = None,
    ) -> list[SearchHit]:
        """Retrieve top_k chunks using dense cosine similarity when available, else TF-IDF."""
        with self._lock:
            chunks = list(self.chunks)

        if not chunks:
            return []

        can_use_dense = (
            query_embedding is not None
            and embedding_provider is not None
            and all(
                c.embedding is not None and c.embedding_provider == embedding_provider
                for c in chunks
            )
        )
        if can_use_dense:
            return self._dense_search(chunks, query_embedding, top_k)
        return self._lexical_search(chunks, query, top_k)

    @staticmethod
    def _dense_search(
        chunks: list[ChunkRecord], query_embedding: list[float], top_k: int
    ) -> list[SearchHit]:
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec)) or 1.0
        matrix = np.asarray([c.embedding for c in chunks], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        norms = np.where(norms == 0, 1.0, norms)
        scores = (matrix @ q_vec) / (norms * q_norm)

        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [
            SearchHit(chunk=chunks[int(i)], score=float(max(0.0, scores[int(i)])))
            for i in ranked_idx
        ]

    @staticmethod
    def _lexical_search(
        chunks: list[ChunkRecord], query: str, top_k: int
    ) -> list[SearchHit]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        doc_tokens = [_tokenize(c.text) for c in chunks]
        n_docs = len(chunks)
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            df.update(set(toks))

        idf = {
            term: math.log((n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }

        q_tf = Counter(q_tokens)
        q_weights = {
            t: (1.0 + math.log(cnt)) * idf.get(t, 1.0) for t, cnt in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0
        q_trigrams = _char_trigrams(query)

        scored: list[SearchHit] = []
        for chunk, toks in zip(chunks, doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            d_weights = {
                t: (1.0 + math.log(cnt)) * idf.get(t, 1.0) for t, cnt in tf.items()
            }
            d_norm = math.sqrt(sum(v * v for v in d_weights.values())) or 1.0
            dot = sum(q_weights.get(t, 0.0) * w for t, w in d_weights.items())
            cosine = dot / (q_norm * d_norm)

            # Small character-trigram Jaccard boost helps with partial/morphological matches
            c_trigrams = _char_trigrams(chunk.text)
            if q_trigrams and c_trigrams:
                overlap = len(q_trigrams & c_trigrams) / len(q_trigrams | c_trigrams)
            else:
                overlap = 0.0

            combined = 0.85 * cosine + 0.15 * overlap
            scored.append(SearchHit(chunk=chunk, score=float(combined)))

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]


class LLMGenerator:
    """Generates grounded answers using the configured LLM or local extractive fallback."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg

    def generate(
        self,
        question: str,
        hits: list[SearchHit],
        provider: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Generate an answer grounded in the retrieved chunks."""
        if not hits:
            return (
                "No relevant passages were found in the knowledge base. "
                "Upload a document or paste text in the Knowledge Base panel first."
            )

        context_blocks = [
            f"[Source {i + 1}: {hit.chunk.doc_title} | score={hit.score:.2f}]\n{hit.chunk.text}"
            for i, hit in enumerate(hits)
        ]
        context_text = "\n\n---\n\n".join(context_blocks)
        system_prompt = (
            "You are a strictly grounded RAG assistant. Follow these rules without exception:\n"
            "1. Answer ONLY using facts explicitly stated in the provided Context sources.\n"
            "2. Do NOT use outside knowledge, assumptions, or unverified extrapolations.\n"
            "3. Cite every claim inline using [Source 1], [Source 2], etc.\n"
            "4. If the provided Context does not contain enough information to answer the question, "
            "reply clearly: 'I could not find enough information in the indexed documents to answer that.'"
        )

        if provider == "openai":
            return self._call_openai(system_prompt, context_text, question, history)
        if provider == "gemini":
            return self._call_gemini(system_prompt, context_text, question, history)
        if provider == "ollama":
            return self._call_ollama(system_prompt, context_text, question, history)
        return self._local_extractive_answer(question, hits)

    def _call_openai(
        self,
        system_prompt: str,
        context_text: str,
        question: str,
        history: list[dict[str, str]] | None,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-6:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            }
        )
        headers = {
            "Authorization": f"Bearer {self.cfg.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.cfg.openai_model,
            "messages": messages,
            "temperature": 0.2,
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_gemini(
        self,
        system_prompt: str,
        context_text: str,
        question: str,
        history: list[dict[str, str]] | None,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.cfg.gemini_model}:generateContent?key={self.cfg.gemini_api_key}"
        )
        history_text = ""
        if history:
            recent = [
                f"{m.get('role', 'user').title()}: {m.get('content', '')}"
                for m in history[-6:]
                if m.get("content")
            ]
            if recent:
                history_text = "Recent conversation:\n" + "\n".join(recent) + "\n\n"

        prompt = (
            f"{history_text}"
            f"Context:\n{context_text}\n\nQuestion: {question}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()

    def _call_ollama(
        self,
        system_prompt: str,
        context_text: str,
        question: str,
        history: list[dict[str, str]] | None,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-6:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            }
        )
        url = f"{self.cfg.ollama_base_url.rstrip('/')}/api/chat"
        payload = {"model": self.cfg.ollama_model, "messages": messages, "stream": False}
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()

    @staticmethod
    def _local_extractive_answer(question: str, hits: list[SearchHit]) -> str:
        """Synthesize a grounded answer from top-matching sentences without an external LLM."""
        q_terms = set(_tokenize(question))
        ranked_sentences: list[tuple[float, int, str]] = []

        for idx, hit in enumerate(hits):
            sentences = re.split(r"(?<=[.!?])\s+|\n+", hit.chunk.text)
            for sent in sentences:
                clean = sent.strip()
                if len(clean) < 20:
                    continue
                s_terms = set(_tokenize(clean))
                overlap = len(q_terms & s_terms) / max(1, len(q_terms))
                score = overlap + hit.score * 0.5
                ranked_sentences.append((score, idx + 1, clean))

        ranked_sentences.sort(key=lambda item: item[0], reverse=True)
        selected: list[str] = []
        seen: set[str] = set()
        for _, source_num, sent in ranked_sentences:
            if sent in seen:
                continue
            seen.add(sent)
            selected.append(f"{sent} [Source {source_num}]")
            if len(selected) >= 3:
                break

        if not selected:
            top = hits[0]
            return (
                f"Based on {top.chunk.doc_title} [Source 1]:\n\n{top.chunk.text[:500]}"
            )

        body = "\n\n".join(selected)
        return (
            f"{body}\n\n"
            "(Local Extractive Mode: add OPENAI_API_KEY, GEMINI_API_KEY, or Ollama "
            "in .env for full generative synthesis.)"
        )


class RAGPipeline:
    """High-level coordinator for document ingestion and RAG question answering."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.store = VectorStore(self.cfg.data_dir)
        self.embedder = EmbeddingClient(self.cfg)
        self.generator = LLMGenerator(self.cfg)

    def ingest_text(
        self, title: str, text: str, source_type: str = "text"
    ) -> DocumentRecord:
        """Chunk, optionally embed, and store a document."""
        provider = self.cfg.active_provider()
        chunks = chunk_text(
            text, chunk_size=self.cfg.chunk_size, chunk_overlap=self.cfg.chunk_overlap
        )
        embeddings = self.embedder.embed_texts(chunks, provider) if chunks else None
        return self.store.add_document(
            title=title,
            text=text,
            source_type=source_type,
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
            embeddings=embeddings,
            embedding_provider=provider if embeddings is not None else None,
        )

    def ingest_file(self, filename: str, content: bytes) -> DocumentRecord:
        """Extract text from uploaded file bytes and index it."""
        text = extract_text_from_bytes(filename, content)
        return self.ingest_text(title=filename, text=text, source_type="file")

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant context and generate a cited answer."""
        provider = self.cfg.active_provider()
        k = top_k or self.cfg.top_k

        q_emb_list = self.embedder.embed_texts([question], provider)
        q_emb = q_emb_list[0] if q_emb_list else None

        hits = self.store.search(
            query=question,
            top_k=k,
            query_embedding=q_emb,
            embedding_provider=provider if q_emb is not None else None,
        )
        hits = [h for h in hits if h.score > 0.01]
        answer_text = self.generator.generate(
            question=question, hits=hits, provider=provider, history=history
        )
        return {
            "answer": answer_text,
            "provider": provider,
            "sources": [
                {
                    "index": i + 1,
                    "doc_id": h.chunk.doc_id,
                    "doc_title": h.chunk.doc_title,
                    "chunk_index": h.chunk.chunk_index,
                    "score": round(h.score, 4),
                    "excerpt": h.chunk.text,
                }
                for i, h in enumerate(hits)
            ],
        }


pipeline = RAGPipeline()
