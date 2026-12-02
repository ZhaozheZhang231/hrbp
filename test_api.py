"""Local test entry point. Run with uvicorn test_api:app --host 127.0.0.1."""

import logging
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from hrbp_agent.agent import create_agent


app = FastAPI(title="HRBP Agent Test API", version="1.0.0")
sessions = {}
sessions_lock = Lock()
MAX_SESSIONS = 100


@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(Path(__file__).with_name("test_chat.html"))


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    session_id: str | None = Field(default=None, max_length=100)


class ChatResponse(BaseModel):
    session_id: str
    answer: str


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Omit session_id for a new conversation. Reuse it for follow-up questions."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be blank")

    with sessions_lock:
        session_id = request.session_id
        if session_id is None:
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(status_code=429, detail="Delete an unused session first")
            session_id = str(uuid4())
            sessions[session_id] = {"agent": None, "lock": Lock()}
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        session = sessions[session_id]
        if not session["lock"].acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Session is processing a request")

    try:
        if session["agent"] is None:
            session["agent"] = create_agent()
        result = session["agent"](message)
        return ChatResponse(session_id=session_id, answer=str(result))
    except Exception as error:
        logging.getLogger(__name__).exception("HRBP agent invocation failed")
        # A failed invocation may leave partially appended messages.
        with sessions_lock:
            sessions.pop(session_id, None)
        raise HTTPException(
            status_code=502,
            detail="Agent call failed. The session was cleared. Check server logs.",
        ) from error
    finally:
        session["lock"].release()


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    """Clear the conversation stored in this test process."""
    with sessions_lock:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if not session["lock"].acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Session is processing a request")
        try:
            del sessions[session_id]
        finally:
            session["lock"].release()
