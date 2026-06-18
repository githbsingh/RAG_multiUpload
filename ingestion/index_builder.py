import numpy as np

from rank_bm25 import BM25Okapi

from config.settings import (
    EMBEDDING_MODEL
)


def build_bm25_index(chunks):

    tokenized_chunks = [

        chunk.lower().split()

        for chunk in chunks
    ]
    

    return BM25Okapi(
        tokenized_chunks
    )


def build_embedding_index(chunks):

    embeddings = np.array(

        EMBEDDING_MODEL.embed_documents(
            chunks
        )
    )

    embeddings = embeddings / (

        np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        )

        + 1e-9
    )

    return embeddings