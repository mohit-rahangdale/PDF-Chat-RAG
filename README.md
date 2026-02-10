# PDF Chat RAG — End-to-end demo

Overview
- Minimal Retrieval-Augmented-Generation (RAG) service that lets users upload PDFs and chat with their content.

Requirements
- Create a Python venv and install dependencies:

```bash
python -m venv .venv
.
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Env
- `OPENAI_API_KEY` — required for generation (chat). If you don't have an OpenAI key you can still use the embeddings locally but generation will fail unless you plug another model.

Run

```bash
uvicorn app.main:app --reload --port 8000
```

Endpoints
- `POST /upload_pdf` — form upload (`file`) -> returns `doc_id`.
- `POST /chat` — JSON `{ "doc_id": "...", "query": "...", "top_k": 5 }` -> returns answer and sources.

Storage
- Vector stores and metadata are persisted under `data/{doc_id}/`.

Next steps
- Add authentication, async embedding batching, more robust persistence, and support for other LLMs.
