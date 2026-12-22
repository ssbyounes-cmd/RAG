"""Lexical retrieval: a from-scratch BM25 index and scorer."""

import math
import re

STOPWORDS = {
    "the", "a", "an", "is", "in", "it", "of", "and", "to", "for",
    "with", "on", "as", "by", "this", "that", "are", "be", "or",
    "at", "which", "but", "not", "have", "has", "was", "were", "if",
    "into", "such", "their", "these", "they", "there", "will", "then",
    "what", "how", "does", "do", "did", "can", "why", "when", "where",
    "who", "whom", "would", "should", "no",
}


def tokenize(text: str) -> list[str]:
    """Lowercase a text and split it into alphanumeric tokens.

    Tokens shorter than two characters and stopwords are dropped.

    Args:
        text: The text to tokenize.

    Returns:
        The list of tokens.
    """
    tokens = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def build_bm25_index(chunks: list[dict]) -> dict:
    """Build a BM25 index over a list of chunks.

    The file name is prepended to each chunk's text before tokenizing so
    that a question mentioning a file favors that file's chunks.

    Args:
        chunks: Chunks as produced by the parser (``source`` and ``text``).

    Returns:
        A JSON-serializable dict with the ``inverse_index``
        (token -> {chunk id: frequency}), ``docs_length``, ``idf``,
        ``avgdl`` and ``all_docs``.
    """
    inverse_index: dict = {}
    docs_length = {}

    all_docs = len(chunks)

    for i, chunk in enumerate(chunks):
        file_name = chunk["source"]["file_path"].split("/")[-1]
        tokenized = tokenize(file_name + " " + chunk["text"])
        docs_length[str(i)] = len(tokenized)
        for token in tokenized:
            if token not in inverse_index:
                inverse_index[token] = {}
            if str(i) not in inverse_index[token]:
                inverse_index[token][str(i)] = 1
            else:
                inverse_index[token][str(i)] += 1

    # Average document length
    avgdl = sum(doc_len for doc_len in docs_length.values()) / all_docs

    # Inverse document frequency:
    idf = {}
    for token, freq in inverse_index.items():
        df = len(freq)
        idf[token] = math.log(1 + ((all_docs - df + 0.5) / (df + 0.5)))

    bm25_index = {
        "inverse_index": inverse_index,
        "docs_length": docs_length,
        "idf": idf,
        "avgdl": avgdl
    }
    return bm25_index


def retrieve(query: str, k: int, bm25_index: dict) -> list[tuple[str, float]]:
    """Rank the chunks of an index against a query with BM25.

    For every query token, each chunk containing it receives
    ``idf * tf-saturation``; the scores of all query tokens are summed.

    Args:
        query: The search query.
        k: Number of chunks to return.
        bm25_index: Index built by :func:`build_bm25_index`.

    Returns:
        Up to ``k`` ``(chunk id, score)`` pairs, best first. Fewer than
        ``k`` if not enough chunks match the query.
    """
    tokenized_q = tokenize(query)
    scores: dict = {}
    k1, b = 1.5, 0.75
    avgdl = bm25_index["avgdl"]
    for token in tokenized_q:
        if token in bm25_index["inverse_index"]:
            chunks_freq = bm25_index["inverse_index"][token]
            token_idf = bm25_index["idf"][token]

            for chunk_id, ftd in chunks_freq.items():
                chunk_len = bm25_index["docs_length"][chunk_id]
                score = token_idf * (
                    (ftd * (k1 + 1))
                    / (ftd + k1 * (1 - b + b * (chunk_len / avgdl)))
                )
                if chunk_id not in scores:
                    scores[chunk_id] = score
                else:
                    scores[chunk_id] += score

    top_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    if k > len(top_sorted):
        k = len(top_sorted)

    return top_sorted[:k]
