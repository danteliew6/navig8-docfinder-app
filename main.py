from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import finder

app = FastAPI(title="Navig8 Document Finder")

class Chat(BaseModel):
    message: str
    history: list[str] = []       # earlier user messages
    context: dict[str, str] = {}  # parameter values resolved so far, e.g. {"vesselId": "V0006"}
    pending: list[str] = []       # link_ids still waiting for input
    conversation_id: str | None = None   # Genie conversation (holds the chat history in genie mode)
    mode: str | None = None              # 'genie' (default) or 'pipeline'
    last_links: list[str] = []    # links shown in the previous turn (for follow-ups like 'what about vessel 200')
    choices: dict[str, list[dict]] = {}   # candidates offered last turn, per parameter

@app.post("/api/chat")
def chat(c: Chat):
    return finder.handle(c.message, c.history, c.context, c.pending, c.choices, c.last_links, c.conversation_id, c.mode)

@app.get("/health")
def health(): return {"ok": True}

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index(): return FileResponse("static/index.html")
