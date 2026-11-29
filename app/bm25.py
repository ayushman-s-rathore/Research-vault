from pathlib import Path
from langchain_community.retrievers import BM25Retriever
from app.ingestion import PROJECT_ROOT, get_all_chunks

def get_bm25_retriever(directory: str | Path = PROJECT_ROOT / "papers", k: int=5):
    all_chunks = get_all_chunks(directory)
    retriever = BM25Retriever.from_documents(
        documents=all_chunks, 
        preprocess_func=lambda text: text.lower().split(),
        k=k)
    
    return retriever
