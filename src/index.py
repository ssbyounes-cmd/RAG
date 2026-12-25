"""Indexing: chunk the corpus and persist the lexical and semantic indexes."""

import json
import os

import torch

from src.bm25 import build_bm25_index
from src.cli import (
    BM25_INDEX_PATH,
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    PROCESSED_DIR,
    RAW_DATA_DIR
)
from src.embeddings import get_mini_model
from src.parser import parse_files


def build_index(max_chunk_size: int) -> None:
    """Chunk ``data/raw`` and save the indexes under ``data/processed``.

    Writes three files: the BM25 index (``bm25_index.json``), the chunks
    with their sources (``chunks.json``) and the chunk embeddings
    (``minimodel_embeddings.pt``).

    Args:
        max_chunk_size: Maximum chunk length in characters.

    Raises:
        ValueError: If ``max_chunk_size`` is not between 1 and
            ``2000``.
    """
    if not 0 < max_chunk_size <= 2000:
        raise ValueError(
            f"Invalid max_chunk_size={max_chunk_size}. "
            f"Must be a positive integer between 1 and 2000."
        )

    # Chunking
    corpus = parse_files(RAW_DATA_DIR, max_chunk_size)

    # Lexical indexing
    bm25_index = build_bm25_index(corpus)

    # Semantic indexing (the file name is prepended, as in the BM25 index)
    model = get_mini_model()
    embeddings = model.encoder(
        [chunk["source"]["file_path"].split("/")[-1] + " " + chunk["text"]
         for chunk in corpus],
        True,
    )

    # Saving files
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    torch.save(embeddings, EMBEDDINGS_PATH)

    with open(BM25_INDEX_PATH, "w") as f:
        json.dump(bm25_index, f, indent=4)

    with open(CHUNKS_PATH, "w") as f:
        json.dump(
            [{"text": chunk["text"], "source": chunk["source"]}
             for chunk in corpus],
            f, indent=4,
        )