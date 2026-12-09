"""Local web interface for the existing assistant. Run one Uvicorn worker."""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator
from src.guards import InputRejected, GuardUnavailable

ROOT = Path(__file__).resolve().parent
log = logging.getLogger(__name__)

# Questions only: these topics are present in the existing HRFIN, PMO and HR sources.
SUGGESTIONS = (
    {"topic": "Payroll", "question": "When is salary credited if month-end is a bank holiday?"},
    {"topic": "Leave", "question": "How early should I apply for Privilege Leave?"},
    {"topic": "Reimbursements", "question": "What is the training reimbursement cap and submission deadline?"},
    {"topic": "Projects", "question": "When is a project change minor rather than major?"},
    {"topic": "People", "question": "Which approvals are needed for provisional joining while BGV is incomplete?"},
    {"topic": "IT support", "question": "What are the P2 escalation and mitigation-plan deadlines?"},
)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: StrictStr = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a question.")
        return value.strip()


class Answer(BaseModel):
    answer: StrictStr
    sources: list[dict[str, Any]] = Field(default_factory=list)
    # Unknown remains unknown; never coerce a missing flag into a cache miss.
    cache_hit: StrictBool | None = None

    @field_validator("answer")
    @classmethod
    def substantive(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty assistant response")
        return value


def load_assistant():
    # Import and initialize only at server startup, not on import or per request.
    from src.rag import RAGKnowledgeAssistant
    return RAGKnowledgeAssistant()


def create_app(assistant_factory: Callable[[], Any] | None = None) -> FastAPI:
    """The factory seam permits tests with isolated storage; defaults are untouched."""
    factory = assistant_factory or load_assistant

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        loop = asyncio.get_running_loop()
        # Keep init/ask/close on one thread, including local SQLite/Qdrant access.
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-assistant")
        application.state.assistant = None
        application.state.busy = False
        application.state.worker = worker
        try:
            try:
                application.state.assistant = await loop.run_in_executor(worker, factory)
            except Exception as exc:
                log.error("Assistant startup failed (%s). Check local models and index access.",
                          type(exc).__name__)
            yield
        finally:
            assistant = application.state.assistant
            application.state.assistant = None
            if assistant is not None:
                try:
                    await loop.run_in_executor(worker, assistant.close)
                except Exception as exc:
                    log.error("Assistant shutdown failed (%s).", type(exc).__name__)
            worker.shutdown(wait=True)

    application = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan,
                          docs_url=None, redoc_url=None, openapi_url=None)
    templates = Jinja2Templates(directory=str(ROOT / "templates"))
    application.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

    @application.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(request=request, name="index.html",
                                          context={"suggestions": SUGGESTIONS})

    @application.get("/health")
    async def health():
        # Readiness only; no model generation, cache access or database queries.
        ready = application.state.assistant is not None
        return JSONResponse({"status": "ready" if ready else "unavailable",
                             "busy": application.state.busy},
                            status_code=200 if ready else 503,
                            headers={"Cache-Control": "no-store"})

    @application.post("/ask", response_model=Answer)
    async def ask(question: Question, response: Response):
        assistant = application.state.assistant
        if assistant is None:
            raise HTTPException(503, "The assistant is unavailable. Please try again after the local service is ready.")
        if application.state.busy:
            raise HTTPException(409, "An answer is already being prepared. Please wait for it to finish.")
        application.state.busy = True
        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(application.state.worker, assistant.ask, question.question)

        def finished(future):
            application.state.busy = False
            # Observe exceptions even if the HTTP client disconnected.
            if not future.cancelled():
                future.exception()

        work.add_done_callback(finished)
        try:
            result = await asyncio.shield(work)
            adapted = Answer.model_validate(result)
        except InputRejected as exc:
            raise HTTPException(400, str(exc)) from None
        except GuardUnavailable:
            raise HTTPException(503, "Security validation is unavailable. Please try again after the local service is ready.") from None
        except Exception as exc:
            log.error("Question processing failed (%s).", type(exc).__name__)
            raise HTTPException(503, "Unable to get an answer right now. Please try again.") from None
        response.headers["Cache-Control"] = "no-store"
        return adapted

    return application


app = create_app()
