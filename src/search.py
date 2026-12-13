"""Retrieval: load the saved indexes and search a query or a whole dataset."""

import json
import os

import torch

from src.hybrid import hybrid_retrieval
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def load_index() -> tuple:
    """Load the indexes saved by :func:`src.index.build_index`.

    Returns:
        A tuple ``(bm25_index, chunks, embeddings)``.
    """
    try:
        with open("data/processed/bm25_index.json", "r") as f:
            bm25_index = json.load(f)
        with open("data/processed/chunks.json", "r") as f:
            chunks: list[dict] = json.load(f)
        embeddings = torch.load("data/processed/minimodel_embeddings.pt")
    except OSError:
        raise FileNotFoundError(
            "Index files not found. Please run 'python -m src index' first."
        )
    return bm25_index, chunks, embeddings


def single_search(
    query: str, k: int, files: tuple | None = None
) -> list[MinimalSource]:
    """Return the top-k sources for one query.

    Args:
        query: The search query.
        k: Number of sources to return.
        files: Already loaded index (see :func:`load_index`); loaded from
            disk if omitted.

    Returns:
        The ``k`` best sources (file path and character range), best first.
    """
    if not 0 < k <= 20:
        raise ValueError(f"Invalid k={k}. Must be a positive integer between 1 and 20.")
    if files is None:
        files = load_index()
    bm25_index, chunks, embeddings = files

    scores = hybrid_retrieval(embeddings, k, bm25_index=bm25_index, query=query)

    topk = []
    for score in scores:
        chunk_id = int(score[0])
        topk.append(MinimalSource(**chunks[chunk_id]["source"]))

    return topk


def search_data(dataset_path: str, k: int, save_directory: str) -> None:
    """Search every question of a dataset and save the results as JSON.

    The output is a :class:`StudentSearchResults` written in
    ``save_directory`` under the dataset's file name.

    Args:
        dataset_path: Path of the questions JSON file.
        k: Number of sources to retrieve per question.
        save_directory: Directory where the results are saved.
    """
    with open(dataset_path, "r") as f:
        all_query = json.load(f)
    files = load_index()

    ragsets = RagDataset(**all_query)
    results: list[MinimalSearchResults] = []
    for query in ragsets.rag_questions:
        question_id = query.question_id
        question = query.question
        minsrc = single_search(question, k, files)
        results.append(
            MinimalSearchResults(
                question_id=question_id,
                question=question,
                retrieved_sources=minsrc,
            )
        )

    os.makedirs(save_directory, exist_ok=True)

    name = dataset_path.split("/")[-1] if "/" in dataset_path else dataset_path
    save_directory += "/" if not save_directory.endswith("/") else ""
    with open(save_directory + name, "w") as f:
        json.dump(
            StudentSearchResults(search_results=results, k=k).model_dump(),
            f, indent=4,
        )
