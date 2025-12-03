# app/rag.py
import os
from typing import List, Dict, Any
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")

# --- PDF loading & text extraction ---
def extract_text_from_pdf(path: str) -> str:
    text_pages = []
    try:
        reader = PdfReader(path)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_pages.append(text)
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}")
    return "\n".join(text_pages)

def load_pdfs_from_folder(folder: str) -> List[Dict[str, Any]]:
    """
    Loads all PDFs from `folder` and returns list of dicts:
    [{"text": ..., "metadata": {"source": filepath}}]
    """
    items = []
    for fname in os.listdir(folder):
        if fname.lower().endswith(".pdf"):
            full = os.path.join(folder, fname)
            txt = extract_text_from_pdf(full)
            if txt.strip():
                items.append({"text": txt, "metadata": {"source": full}})
    return items

# --- chunking ---
def chunk_documents(docs: List[Dict[str, Any]], chunk_size: int = 1000, overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    texts, metadatas = [], []
    for d in docs:
        chunks = splitter.split_text(d["text"])
        texts.extend(chunks)
        metadatas.extend([d["metadata"]] * len(chunks))
    return texts, metadatas

# --- embeddings + chroma index creation ---
def create_or_load_vectorstore(texts: List[str], metadatas: List[dict], persist_dir: str = PERSIST_DIR):
    # Embeddings via OpenAI
    embeddings = OpenAIEmbeddings()
    # Create or load Chroma
    vectordb = Chroma.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas, persist_directory=persist_dir)
    vectordb.persist()
    return vectordb

# --- build QA chain ---
def build_qa_chain(vectordb: Chroma):
    llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)
    return qa

# --- convenience full ingest pipeline ---
def ingest_folder(folder: str = "./data"):
    docs = load_pdfs_from_folder(folder)
    if not docs:
        return {"status": "no_pdfs_found"}
    texts, metadatas = chunk_documents(docs)
    vectordb = create_or_load_vectorstore(texts, metadatas)
    return {"status": "ingested", "num_chunks": len(texts)}

# --- query function ---
def answer_query(query: str, vectordb: Chroma):
    qa = build_qa_chain(vectordb)
    resp = qa.run(query)
    return resp

# helper to load vectorstore when server starts
def load_vectorstore(persist_dir: str = PERSIST_DIR):
    if not os.path.exists(persist_dir):
        return None
    embeddings = OpenAIEmbeddings()
    vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vectordb
