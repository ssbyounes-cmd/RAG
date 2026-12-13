"""Hybrid retrieval: fuse BM25 and semantic rankings (Reciprocal Rank Fusion)."""

import torch

from src.bm25 import retrieve
from src.embeddings import MiniModel

model = MiniModel("sentence-transformers/all-MiniLM-L6-v2")


def hybrid_retrieval(
    embeddings: torch.Tensor, k: int, bm25_index: dict, query: str
) -> list:
    """Combine the lexical and semantic rankings into one result list.

    Each chunk scores ``1 / (60 + rank)`` in every ranking it appears in;
    the scores are summed and the chunks sorted by total score.

    Args:
        embeddings: Chunk embeddings of the semantic index.
        k: Number of chunks to return.
        bm25_index: Lexical index built by ``build_bm25_index``.
        query: The search query.

    Returns:
        Up to ``k`` ``(chunk id, fused score)`` pairs, best first.
    """
    rrf_scores: dict = {}
    semantic_scores = model.retrieve(query, k, embeddings)

    bm25_scores = retrieve(query, k=k, bm25_index=bm25_index)

    for rank, chunk in enumerate(bm25_scores):
        rrf_scores[chunk[0]] = 1 / (60 + rank)

    for rank, chunk in enumerate(semantic_scores.tolist()):
        if str(chunk) not in rrf_scores:
            rrf_scores[str(chunk)] = 0.0
        rrf_scores[str(chunk)] += 1 / (60 + rank)

    hybrid = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [hybrid[i] for i in range(k)] if k < len(hybrid) else hybrid
