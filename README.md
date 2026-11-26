# RAG Chatbot Website (Python + FastAPI)

A full-stack Retrieval-Augmented Generation (RAG) chatbot web application built with **Python**, **FastAPI**, and a responsive vanilla **HTML/CSS/JS** frontend.

## Features

- **Document Ingestion**: Upload `.pdf`, `.md`, `.txt`, `.csv`, `.json`, `.log`, or `.py` files, or paste raw text notes directly in the UI.
- **Chunking & Retrieval**: Paragraph/sentence-aware overlapping chunking with persistent storage (`data/store.json`), dense cosine similarity (OpenAI/Gemini embeddings), and an offline TF-IDF + character-trigram fallback.
- **Multi-Provider LLM Support**:
  - `openai` (`OPENAI_API_KEY`)
  - `gemini` (`GEMINI_API_KEY`)
  - `ollama` (local Ollama server)
  - `local` (zero-config offline extractive mode with source citations)
- **Web UI**: Light/dark theme support (`color-scheme: light dark` + toggle), accessible chat log, expandable source citations with similarity scores, and XSS-safe DOM rendering.

## Quick Start

```bash
# 1. Activate the virtual environment
source .venv/bin/activate

# 2. (Optional) Configure an LLM provider
cp .env.example .env

# 3. Start the web server
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
.venv/bin/pytest -v
```
