# RAG Knowledge Assistant

A local application for asking questions about company documents, including HR,
payroll, project management and IT policies. It retrieves relevant document
passages, generates an answer and displays supporting source citations in a web interface.

## Technology and models

- **Python 3.12** for the backend.
- **BGE-small-en-v1.5** (`BAAI/bge-small-en-v1.5`) for 384-dimensional embeddings.
- **Qdrant Local** for storing and searching document vectors and text.
- **Ollama with Qwen3:8B** (`qwen3:8b`) for answers and the output-validation judge.
- **SQLite** for persistent response caching.
- **FastAPI**, Jinja2, HTML, CSS and JavaScript for the web application.
- **Guardrails AI** for input and output checks.

## How the pipeline works

1. **Ingest documents:** extract text and tables, then split them into chunks with source metadata.
2. **Build the index:** generate BGE embeddings and store the vectors, text and metadata in Qdrant.
3. **Process a question:** validate the input and check the response cache. On a cache miss,
   embed the question and retrieve relevant chunks.
4. **Generate an answer:** send the question and evidence to Qwen3 through Ollama, then check
   the output and return the answer with evidence citations.
5. **Reuse responses:** cache eligible answers in SQLite. Cache hits still undergo output
   validation; the interface shows the actual Cache Hit or Cache Miss status.

## Local setup

You need Python 3.12, the `uv` package manager, Ollama with `qwen3:8b` installed,
and a modern browser. BGE model files must be available locally, or internet access
is needed for the initial model download.

Run setup commands in Windows PowerShell from the project root:

```powershell
Set-Location E:\RAG_Knowledge_Assistant
```

If the project is elsewhere, use its actual location. Create an environment only
if `.venv` does not already exist:

```powershell
uv venv --python 3.12 .venv
```

Install dependencies into that environment:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Check that `qwen3:8b` appears in the local model list:

```powershell
ollama list
```

If Ollama is not already running, start it in a separate terminal:

```powershell
ollama serve
```

The application's default Ollama address is `http://127.0.0.1:11434`.

## Run the web application

From the project root, run:

```powershell
.venv\Scripts\python.exe -B -m uvicorn webapp:app --host 127.0.0.1 --port 8000 --workers 1
```

Wait for startup to complete, then open **http://127.0.0.1:8000** in your browser.
Enter a question or select a suggestion, then inspect the answer and supporting sources.
Stop the server with **Ctrl+C**.

Use one worker without `--reload`, and avoid running another application instance
against the same local index. This is a local, single-process prototype.

## Knowledge base

The `data/` folder contains ten original documents in PDF, DOCX, XLSX, PPTX and HTML
formats. The active knowledge index is in `storage/qdrant/`; response caching uses
`storage/response_cache.sqlite3`. Qdrant runs locally without a separate database server.

**An already-populated index does not need ingestion when starting the application.**
Keep the complete index folder when moving the project. Also retain the matching BGE
model files, which are stored outside the project in the local model cache.

Only when intentionally building or updating the index from `data/`, with the web
application stopped, run:

```powershell
.venv\Scripts\python.exe -B main.py ingest
```

See [GUIDE.md](GUIDE.md) for detailed usage and troubleshooting.
