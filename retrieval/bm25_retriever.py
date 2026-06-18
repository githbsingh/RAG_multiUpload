from rank_bm25 import BM25Okapi

def create_bm25(chunks):

    tokenized = [
        chunk.lower().split()
        for chunk in chunks
    ]

    return BM25Okapi(tokenized)