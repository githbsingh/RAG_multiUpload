import numpy as np

def create_embeddings(
        chunks,
        embedding_model
):

    embeddings = embedding_model.embed_documents(
        chunks
    )

    embeddings = np.array(
        embeddings
    )

    embeddings = embeddings / (
        np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        ) + 1e-9
    )

    return embeddings