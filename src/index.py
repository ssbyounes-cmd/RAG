"""Indexing: chunk the corpus and persist the lexical and semantic indexes."""

import json
import os

import torch

from src.bm25 import build_bm25_index
from src.embeddings import MiniModel
from src.parser import parse_files


def build_index(max_chunk_size: int) -> None:
    """Chunk ``data/raw`` and save the indexes under ``data/processed``.

    Writes three files: the BM25 index (``bm25_index.json``), the chunks
    with their sources (``chunks.json``) and the chunk embeddings
    (``minimodel_embeddings.pt``).

    Args:
        max_chunk_size: Maximum chunk length in characters.
    """
    # Chunking
    corpus = parse_files("data/raw", max_chunk_size)

    # Lexical indexing
    bm25_index = build_bm25_index(corpus)

    # Semantic indexing (the file name is prepended, as in the BM25 index)
    model = MiniModel("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encoder(
        [chunk["source"]["file_path"].split("/")[-1] + " " + chunk["text"]
         for chunk in corpus],
        True,
    )

    # Saving files
    os.makedirs("data/processed", exist_ok=True)
    torch.save(embeddings, "data/processed/minimodel_embeddings.pt")

    with open("data/processed/bm25_index.json", "w") as f:
        json.dump(bm25_index, f, indent=4)

    with open("data/processed/chunks.json", "w") as f:
        json.dump(
            [{"text": chunk["text"], "source": chunk["source"]}
             for chunk in corpus],
            f, indent=4,
        )
