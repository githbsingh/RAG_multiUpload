import streamlit as st
import tempfile
import numpy as np
from graph.workflow import graph

from ingestion.pdf_loader import load_pdf
from ingestion.chunking import create_chunks
from ingestion.document_loader import load_document
from ingestion.index_builder import (
    build_bm25_index,
    build_embedding_index
)

from config.settings import (
    EMBEDDING_MODEL
)

st.title(
    "Enterprise Data Engineering Assistant"
)

uploaded_files = st.file_uploader(
    "Upload Documents",
    accept_multiple_files=True,
    type=[
        "pdf",
        "docx",
        "txt",
        "csv",
        "xlsx",
        "pptx",
        "json"
    ]
)

if uploaded_files:
    all_chunks = []
    for uploaded_file in uploaded_files:
        #st.write(uploaded_file.name)
        #st.write(uploaded_file.type)
        #st.write(uploaded_file.size)
        import os

        ext = os.path.splitext(
            uploaded_file.name
        )[1]

        with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=ext
        ) as tmp:
            tmp.write(uploaded_file.read())

        file_path = tmp.name

    with st.spinner(
            "Reading Files..."
    ):

        text = load_document(
        file_path
    )

    with st.spinner(
            "Creating Chunks..."
    ):

        chunks = create_chunks(
            text
        )
        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": uploaded_file.name,
                "type": ext
            })

    with st.spinner(
            "Building BM25..."
    ):

        bm25_index = build_bm25_index(
            [c["text"] for c in all_chunks]
        )
        #st.write("BM25 Index Built", bm25_index)
        

    with st.spinner(
            "Building Embeddings..."
    ):

        embeddings = build_embedding_index(
            [c["text"] for c in all_chunks]
        )

    query = st.text_input(
        "Ask your question"
    )

    if st.button(
            "Submit"
    ):
        
        st.write("Chunks Count:", len(chunks))
        bm25_scores = bm25_index.get_scores(query.lower().split())
        bm25_top_idx = np.argsort(bm25_scores)[::-1][:3]
        #st.write("bm25_top_idx",bm25_top_idx)
        #st.write("BM25 Scores:", bm25_scores)
        #st.write("State Keys Being Sent:")
        payload = {
            "query": query,
            "chunks": [c["text"] for c in all_chunks],
            "chunk_metadata": all_chunks,
            "bm25_index": bm25_index,
            "embeddings": embeddings,
            "embedding_model": EMBEDDING_MODEL
            }
    
        result = graph.invoke(payload)

        st.success(
            result["answer"]
        )
        


        