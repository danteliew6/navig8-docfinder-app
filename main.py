from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import finder

app = FastAPI(title="Navig8 Document Finder")


class Chat(BaseModel):
    message: str
    conversation_id: str | None = None   # Genie conversation, created only when a turn escalates
    context: dict[str, str] = {}         # parameters resolved so far, e.g. {"vesselId": "V0064"}
    last_links: list[str] = []           # links shown last turn, for "what about vessel V0010"


@app.post("/api/chat")
def chat(c: Chat):
    return finder.handle(c.message, c.conversation_id, c.context, c.last_links)


@app.get("/health")
def health():
    return {"ok": True}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
