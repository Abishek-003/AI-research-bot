from fastapi import FastAPI
from pydantic import BaseModel

from app.pdf_loader import (
    load_and_split_documents
)

from app.vectorstore import (
    create_vectorstore
)

from app.pipeline import ResearchRAG

app = FastAPI(
    title="Research RAG"
)

rag = None


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():

    return {
        "message":
        "Research RAG Running"
    }


@app.post("/ingest")
def ingest():

    docs = load_and_split_documents()

    create_vectorstore(docs)

    global rag

    rag = ResearchRAG()

    return {
        "status": "success",
        "chunks": len(docs)
    }


@app.post("/chat")
def chat(request: ChatRequest):

    global rag

    if rag is None:

        rag = ResearchRAG()

    return rag.ask(
        request.question
    )