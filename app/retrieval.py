from langchain_qdrant import QdrantVectorStore
from app.core.embeddings import get_embedding_model

def get_retriever(k):
    vectorstore = QdrantVectorStore.from_existing_collection(
        embedding=get_embedding_model(),
        url="http://localhost:6333",
        collection_name="research_papers",
    )
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},)