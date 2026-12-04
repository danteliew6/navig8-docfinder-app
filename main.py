from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import finder

app = FastAPI(title="Navig8 Document Finder")

class Chat(BaseModel):
    message: str
    vessel_id: str | None = None

@app.post("/api/chat")
def chat(c: Chat):
    found = finder.find(c.message, c.vessel_id)
    answer, results = finder.compose(c.message, found)
    return {**found, "answer": answer, "results": results}

@app.get("/api/vessels")
def vessels(): return finder.vessels()

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index(): return FileResponse("static/index.html")
