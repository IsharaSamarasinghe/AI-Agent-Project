# app/main.py
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import Optional
from app import rag, utils

load_dotenv()

DATA_DIR = "./data"
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")

app = FastAPI(title="Gov Service Helper - RAG API")

# try to load existing vectordb at startup
vectordb = rag.load_vectorstore(CHROMA_DIR)

class IngestResponse(BaseModel):
    status: str
    num_chunks: Optional[int] = None

class QueryRequest(BaseModel):
    q: str
    lang: Optional[str] = "en"

@app.on_event("startup")
def startup_event():
    utils.ensure_dir(DATA_DIR)
    utils.ensure_dir(CHROMA_DIR)

@app.post("/ingest", response_model=IngestResponse)
def ingest():
    res = rag.ingest_folder(DATA_DIR)
    # reload vectordb
    global vectordb
    vectordb = rag.load_vectorstore(CHROMA_DIR)
    return res

@app.post("/query")
def query(req: QueryRequest):
    global vectordb
    if vectordb is None:
        raise HTTPException(status_code=400, detail="Vectorstore not found. Run /ingest first.")
    answer = rag.answer_query(req.q, vectordb)
    return {"answer": answer}
