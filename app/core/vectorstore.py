from langchain_qdrant import QdrantVectorStore
from app.core.embeddings import get_embedding_model

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "research_papers"

def get_vectorstore():
    return QdrantVectorStore(
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        embedding=get_embedding_model(),
    )
