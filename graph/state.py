from typing import TypedDict, Any

class RAGState(TypedDict):

    query: str

    chunks: list

    bm25_index: Any

    embeddings: Any

    embedding_model: Any

    retrieved_chunks: list

    reranked_chunks: list

    context: str

    answer: str

    confidence: float

    retrieval_metadata: dict