from graph.state import RAGState
import numpy as np
from guardrails.input_guardrails import (
    validate_query
)
import streamlit as st
from llm.llm_client import (
    generate_answer
)

def validate_query_node(
        state: RAGState
):

    query = state["query"]

    if not validate_query(query):

        raise Exception(
            "Prompt injection detected"
        )

    return state



def retrieve_node(state: RAGState):

    query = state.get("query")
    if not query:
        raise Exception("Missing required key in state: 'query'")

    # Backwards-compatible keys
    chunks = state.get("chunks") or state.get("all_chunks")
    bm25 = state.get("bm25_index") or state.get("bm25")
    embeddings = state.get("embeddings")
    embedding_model = state.get("embedding_model") or state.get("embedding")

    missing = [
        name for name, val in (
            ("chunks", chunks),
            ("bm25_index", bm25),
            ("embeddings", embeddings),
            ("embedding_model", embedding_model),
        ) if val is None
    ]
    if missing:
        raise Exception(
            "Missing required retrieval objects in state: "
            + ", ".join(missing)
            + ".\nEnsure your ingestion/indexing ran and the state contains "
            "these keys (e.g. 'chunks','bm25_index','embeddings','embedding_model'). "
            "Current state keys: "
            + ", ".join(sorted(map(str, state.keys())))
        )

    # ------------------------
    # BM25 Retrieval
    # ------------------------
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:10]
    bm25_top_scores = bm25_scores[bm25_top_idx]

    # ------------------------
    # Dense Retrieval
    # ------------------------
    query_embedding = np.array(embedding_model.embed_query(query))
    query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-9)

    dense_scores = embeddings @ query_embedding
    dense_top_idx = np.argsort(dense_scores)[::-1][:10]
    #dense_scores_top_10 = np.argsort(dense_scores)[::-1][:10]
    dense_top_scores = dense_scores[dense_top_idx]
    
    #st.write('dense_top_scores', dense_top_scores)
    #st.write(all(score < 0.20 for score in dense_top_scores))
    #st.write('bm25_top_scores', bm25_top_scores)
    #st.write(all(score < 0.20 for score in bm25_top_scores))
    if all(score < 0.20 for score in dense_top_scores) and \
         all(score < 0.20 for score in bm25_top_scores):
        state["answer"] = "No context available about the query provided in the document."

        st.write("All dense scores are below 0.20")
        state["route"] = "end"
    else:
        state["route"] = "context"
        #return state

    # ------------------------
    # RRF Re-ranking
    # ------------------------
    rrf_scores = {}
    K = 60

    for rank, idx in enumerate(bm25_top_idx, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (K + rank)

    for rank, idx in enumerate(dense_top_idx, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (K + rank)

    reranked_idx = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    # ------------------------
    # Select Top Context
    # ------------------------
    top_chunks = [chunks[idx] for idx in reranked_idx[:5]]
    confidence = rrf_scores[reranked_idx[0]] if reranked_idx else 0

    #if metadata available 
    chunk_metadata = state.get(
        "chunk_metadata",
        []
    )

    # top_chunks = [
    #     chunk_metadata[idx]
    #     for idx in reranked_idx[:5]
    # ]

    # ------------------------
    # Update LangGraph State
    # ------------------------
    # write both keys for compatibility
    state["reranked_chunks"] = top_chunks
    state["retrieved_chunks"] = top_chunks
    state["confidence"] = confidence
    state["retrieval_metadata"] = {
        "bm25_candidates": bm25_top_idx.tolist(),
        "dense_candidates": dense_top_idx.tolist(),
        "reranked": reranked_idx[:10],
    }
    with st.expander("Reranked Chunks"):
        for chunk in state["reranked_chunks"]:
            st.write(chunk)
    return state

def retrieve_router(state):
    return state["route"]

def context_node(
        state: RAGState
):
    #st.write("Context Chunks:")
    selected = state.get("reranked_chunks", state.get("retrieved_chunks", []))[:5]

    context = "\n\n".join(
        selected
    )

    state["context"] = context

    return state

def llm_node(
        state: RAGState
):

    answer = generate_answer(

        state["context"],

        state["query"]
    )

    state["answer"] = answer

    return state