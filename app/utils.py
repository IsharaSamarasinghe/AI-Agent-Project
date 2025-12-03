# app/utils.py
import os

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def list_pdfs(folder: str):
    return [f for f in os.listdir(folder) if f.lower().endswith(".pdf")]
