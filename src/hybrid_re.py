import torch
from src.bm25 import retreive
from src.llm import Mini_Model

model = Mini_Model("sentence-transformers/all-MiniLM-L6-v2")


def hybrid_retrieval(embeddings, k: int, bm25_index: dict, query: str) -> list:
    rrf_scores = {}
    semantic_scores = model.retrieve(query, k, embeddings)

    bm25_scores = retreive(query, k=k, bm25_index=bm25_index)

    for rank, chunk in enumerate(bm25_scores):  
        rrf_scores[chunk[0]] = 1/(60 + rank)


    for rank, chunk in enumerate(semantic_scores.tolist()):
        if str(chunk) not in rrf_scores:
            rrf_scores[str(chunk)] = 0.0
        rrf_scores[str(chunk)] += 1/(60 + rank)
        
    hybrid = sorted(rrf_scores.items(), key=lambda x:x[1], reverse=True)
    return [hybrid[i] for i in range(k)] if k < len(hybrid) else hybrid



    # for rank, chunk in enumerate(semantic_scores.tolist()):
    #     rrf_scores[str(chunk)] = 1/(60 + rank)

    # for rank, chunk in enumerate(bm25_scores):  
    #     if chunk[0] not in rrf_scores:
    #         rrf_scores[chunk[0]] = 0.0
    #     rrf_scores[chunk[0]] += 1/(60 + rank)