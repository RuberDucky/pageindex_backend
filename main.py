import json
import os
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import litellm


# Ensure local repo package imports work when app runs from pageindex_backend/.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pageindex import PageIndexClient  # noqa: E402


load_dotenv()

APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = APP_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
WORKSPACE_DIR = DATA_DIR / "workspace"
CONVERSATION_STORE = DATA_DIR / "conversations.json"
WORKSPACE_META = WORKSPACE_DIR / "_meta.json"

for directory in (DATA_DIR, UPLOAD_DIR, WORKSPACE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if not CONVERSATION_STORE.exists():
    CONVERSATION_STORE.write_text("{}", encoding="utf-8")

if not WORKSPACE_META.exists():
    WORKSPACE_META.write_text("{}", encoding="utf-8")

app = FastAPI(title="PageIndex Backend", version="0.1.0")
client = PageIndexClient(workspace=str(WORKSPACE_DIR))


class AskRequest(BaseModel):
    doc_id: str = Field(..., description="Document ID returned from upload endpoint")
    question: str = Field(..., min_length=1, description="User question")
    conversation_id: str | None = Field(default=None, description="Optional conversation ID")


class UploadResponse(BaseModel):
    doc_id: str
    doc_name: str
    file_path: str
    page_count: int | None = None
    line_count: int | None = None


class AskResponse(BaseModel):
    conversation_id: str
    doc_id: str
    question: str
    answer: str
    citations: list[str]
    history_count: int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_conversations() -> dict[str, Any]:
    try:
        return json.loads(CONVERSATION_STORE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Conversation store is corrupted: {exc}") from exc


def _save_conversations(data: dict[str, Any]) -> None:
    CONVERSATION_STORE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".md", ".markdown"}:
        raise HTTPException(status_code=400, detail="Only .pdf, .md, and .markdown files are supported")
    return ext


async def _llm_call(model: str, prompt: str) -> str:
    response = await litellm.acompletion(
        model=model.removeprefix("litellm/"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return (response.choices[0].message.content or "").strip()


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse model JSON output: {exc}") from exc


async def _select_pages(question: str, structure_json: str, model: str) -> str:
    prompt = f"""
You are given a user question and a document tree structure.
Select the most relevant pages or line ranges for answering.

Question: {question}
Structure JSON: {structure_json}

Return JSON only with this shape:
{{
  "pages": "1-2,5",
  "reason": "short reason"
}}

Rules:
- For PDFs use page ranges like 1-2,5.
- For Markdown use line ranges like 10-25,40.
- Keep ranges tight and minimal.
""".strip()
    raw = await _llm_call(model, prompt)
    parsed = _extract_json_block(raw)
    pages = str(parsed.get("pages", "")).strip()
    if not pages:
        raise HTTPException(status_code=500, detail="Model did not return pages")
    return pages


async def _answer_from_content(question: str, history: list[dict[str, str]], page_content_json: str, model: str) -> str:
    prior_turns = "\n".join(
        [f"{m['role'].upper()}: {m['content']}" for m in history[-10:]]
    )
    prompt = f"""
You are a document QA assistant. Answer only from the provided content.
If information is missing, say so clearly.

Conversation history:
{prior_turns if prior_turns else "(none)"}

Question:
{question}

Retrieved content JSON (list of page/line entries):
{page_content_json}

Return a concise answer and include citations like [p.3] or [line 42].
""".strip()
    return await _llm_call(model, prompt)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    ext = _normalize_extension(file.filename)
    stored_name = f"{uuid.uuid4()}{ext}"
    stored_path = UPLOAD_DIR / stored_name

    with stored_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        doc_id = await run_in_threadpool(client.index, str(stored_path))
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to index document: {exc}") from exc

    metadata = json.loads(client.get_document(doc_id))
    return UploadResponse(
        doc_id=doc_id,
        doc_name=metadata.get("doc_name", file.filename),
        file_path=str(stored_path),
        page_count=metadata.get("page_count"),
        line_count=metadata.get("line_count"),
    )


@app.get("/documents")
def list_documents() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for doc_id in client.documents:
        docs.append(json.loads(client.get_document(doc_id)))
    return docs


@app.get("/documents/{doc_id}")
def get_document_metadata(doc_id: str) -> JSONResponse:
    data = json.loads(client.get_document(doc_id))
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return JSONResponse(content=data)


@app.post("/chat/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest) -> AskResponse:
    doc_check = json.loads(client.get_document(payload.doc_id))
    if "error" in doc_check:
        raise HTTPException(status_code=404, detail=doc_check["error"])

    conversation_id = payload.conversation_id or str(uuid.uuid4())
    conversations = _load_conversations()
    record = conversations.get(conversation_id)

    if record is None:
        record = {
            "conversation_id": conversation_id,
            "doc_id": payload.doc_id,
            "created_at": _utc_now_iso(),
            "messages": [],
        }
    elif record.get("doc_id") != payload.doc_id:
        raise HTTPException(
            status_code=400,
            detail="conversation_id belongs to a different doc_id",
        )

    structure_json = client.get_document_structure(payload.doc_id)
    selected_pages = await _select_pages(payload.question, structure_json, client.retrieve_model)
    page_content_json = client.get_page_content(payload.doc_id, selected_pages)
    answer = await _answer_from_content(
        payload.question,
        record["messages"],
        page_content_json,
        client.retrieve_model,
    )

    record["messages"].append(
        {"role": "user", "content": payload.question, "timestamp": _utc_now_iso()}
    )
    record["messages"].append(
        {"role": "assistant", "content": answer, "timestamp": _utc_now_iso()}
    )
    record["updated_at"] = _utc_now_iso()
    conversations[conversation_id] = record
    _save_conversations(conversations)

    citations = [item.strip() for item in selected_pages.split(",") if item.strip()]
    return AskResponse(
        conversation_id=conversation_id,
        doc_id=payload.doc_id,
        question=payload.question,
        answer=answer,
        citations=citations,
        history_count=len(record["messages"]),
    )


@app.get("/chat/history/{conversation_id}")
def get_history(conversation_id: str) -> JSONResponse:
    conversations = _load_conversations()
    record = conversations.get(conversation_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return JSONResponse(content=record)


@app.delete("/chat/history/{conversation_id}")
def delete_history(conversation_id: str) -> dict[str, str]:
    conversations = _load_conversations()
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")
    del conversations[conversation_id]
    _save_conversations(conversations)
    return {"status": "deleted", "conversation_id": conversation_id}
