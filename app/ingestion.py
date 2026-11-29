import hashlib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in {None, ""}:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore

from app.core.embeddings import get_embedding_model


def ingest_pdf(file_path: str| Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:

    path =Path(file_path)
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError("Invalid PDF file")

    if chunk_overlap > chunk_size:
        raise ValueError("Chunk overlap cannot be larger than chunk size")

    paper_id = hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    loader = PyMuPDF4LLMLoader(str(path), mode="page")
    pages = loader.load()

    for page in pages:
        page.metadata.update({
            "paper_id": paper_id,
            "source": path.name,
            "page": page.metadata["page"] + 1,
        })

        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index = True
    )

    chunks = text_splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_id"] = f"{paper_id}_{i}"

    return chunks

def index_pdfs(directory: str | Path, chunk_size: int = 1000, chunk_overlap: int = 200):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Invalid directory")

    all_chunks = []
    for file in directory.glob("*.pdf"):
        print(f"Processing {file.name}")
        all_chunks.extend(ingest_pdf(file, chunk_size, chunk_overlap))

    if not all_chunks:
        print("No PDF chunks found.")
        return 0

    QdrantVectorStore.from_documents(
        documents=all_chunks,
        embedding=get_embedding_model(),
        url="http://localhost:6333",
        collection_name="research_papers",
    )
    print(f"Indexed {len(all_chunks)} chunks")
    return len(all_chunks)

def get_all_chunks(directory: str | Path, chunk_size: int = 1000, chunk_overlap: int = 200):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Invalid directory")

    all_chunks = []
    for file in directory.glob("*.pdf"):
        all_chunks.extend(ingest_pdf(file, chunk_size, chunk_overlap))

    return all_chunks

if __name__ == "__main__":
    index_pdfs(PROJECT_ROOT / "papers")
