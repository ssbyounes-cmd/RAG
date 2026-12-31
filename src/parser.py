"""Corpus parsing: read the raw files and turn them into located chunks."""

from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.chunking import chunk_py, chunk_txt
from src.cli import PYTHON_SEPARATORS, TEXT_SEPARATORS
from src.models import MinimalSource


def parse_files(files_path: str, max_chunk_size: int) -> list[dict[str, Any]]:
    """Chunk every ``.md``, ``.txt`` and ``.py`` file under a directory.

    Args:
        files_path: Root directory of the corpus.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        The chunks of all files, each a dict with a ``source``
        (:class:`MinimalSource` as dict) and its ``text``.

    Raises:
        ValueError: If ``files_path`` is not a directory.
        FileNotFoundError: If it contains no file to index.
    """
    root = Path(files_path)
    if not root.is_dir():
        raise ValueError(
            f"'{files_path}' does not exist or is not a directory.")
    files = [
        f for f in root.rglob("*")
        if f.suffix in [".md", ".txt", ".py"] and f.is_file()
    ]
    if not files:
        raise FileNotFoundError(
            f"No .md, .txt or .py files found under {files_path}.")

    register: list[dict[str, Any]] = []
    for file in tqdm(files, desc="Indexing", unit="file"):
        indexed_file = index_file(file, max_chunk_size)
        register.extend(indexed_file)
    if not register:
        raise ValueError(f"No non-empty content to index in {files_path}.")
    return register


def index_file(file: Path, maxsize: int) -> list[dict[str, Any]]:
    """Split one file into chunks and locate each one in the file.

    Args:
        file: Path of the file to chunk.
        splitter: Chunking strategy matching the file type.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        The chunks of the file, each a dict with a ``source`` (path and
        character range) and its ``text``. Empty if the file is unreadable.
    """
    try:
        file_content = file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    if file.suffix in [".txt", ".md"]:
        chunks = chunk_txt(file_content, TEXT_SEPARATORS, maxsize)
    else:
        chunks = chunk_py(file_content, PYTHON_SEPARATORS, maxsize)
        
    chunks = [chunk for chunk in chunks if chunk.strip()]

    file_chunks: list[dict[str, Any]] = []
    last_idx = 0
    for chunk in chunks:
        first_idx = file_content.find(chunk, last_idx)
        if first_idx == -1:
            first_idx = last_idx
        last_idx = first_idx + len(chunk)
        source = MinimalSource(
            file_path=str(file),
            first_character_index=first_idx,
            last_character_index=last_idx,
        )
        file_chunks.append({"source": source.model_dump(), "text": chunk})

    return file_chunks
