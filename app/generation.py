from app.core.llm import get_llm
from app.ingestion import PROJECT_ROOT
from app.prompts import RAG_PROMPT
from app.retrieval import get_retriever
from app.bm25 import get_bm25_retriever
from app.rerank import rerank

INSUFFICIENT_EVIDENCE = (
    "I couldn't find sufficient evidence in the "
    "retrieved research papers."
)

def format_context(docs):
    passages = []
    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata
        passages.append(
            f"[{i}]\n"
            f"Paper: {metadata.get('source', 'Unknown')}\n"
            f"Page: {metadata.get('page', 'Unknown')}\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n".join(passages)

def get_hybrid_candidates(question, k):
    dense = get_retriever(k=k)
    bm25 = get_bm25_retriever(k=k)
    docs = dense.invoke(question)
    bm25_docs = bm25.invoke(question)

    return bm25_docs, docs

def reciprocal_rank_fusion(ranked_list, k:int =60, top_n =20):
    scores = {}
    documents= {}

    for docs in ranked_list:
        for rank, doc in enumerate(docs , start = 1):
            chunk_id = doc.metadata["chunk_id"]

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0) + 1.0 / (k+rank)
            )

            documents[chunk_id] = doc
    ranked_ids = sorted( scores, key= scores.get, reverse=True )[:top_n]

    return [{
        "document": documents[chunk_id],
        "score": scores[chunk_id]
    } for chunk_id in ranked_ids]



def ask_research_vault(question, k:int = 5):
    dense, bm25 = get_hybrid_candidates(question, k=k)

    fused_results = reciprocal_rank_fusion([dense, bm25], top_n=20)

    final_results = rerank(question, fused_results, top_k=k)

    if not final_results:
        return {
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
        }


    chain = RAG_PROMPT | get_llm()

    response = chain.invoke({
        "question": question,
        "context": format_context([doc["document"] for doc in final_results]),
    })
   

    sources = [
        {
            "reference": f"[{i}]",
            "paper": doc["document"].metadata.get("source"),
            "page": doc["document"].metadata.get("page"),
            "chunk_id": doc["document"].metadata.get("chunk_id"),
            "text": doc["document"].page_content,
            "rank": i,
            "score": doc["score"],
        }
        for i, doc in enumerate(final_results, start=1)
    ]

    return {
        "answer": response.content,
        "sources": sources,
    }
