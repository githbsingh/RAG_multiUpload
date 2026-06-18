def reciprocal_rank_fusion(
        bm25_idxs,
        dense_idxs,
        k=60
):

    scores = {}

    for rank, idx in enumerate(
            bm25_idxs,
            start=1):

        scores[idx] = (
            scores.get(idx, 0)
            + 1 / (k + rank)
        )

    for rank, idx in enumerate(
            dense_idxs,
            start=1):

        scores[idx] = (
            scores.get(idx, 0)
            + 1 / (k + rank)
        )

    reranked = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return reranked, scores