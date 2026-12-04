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
    choices: dict[str, list[dict]] = {}   # candidates offered last turn, per parameter

@app.post("/api/chat")
def chat(c: Chat):
    return finder.find(c.message, c.history, c.context, c.pending, c.choices)

@app.get("/health")
def health(): return {"ok": True}

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index(): return FileResponse("static/index.html")
