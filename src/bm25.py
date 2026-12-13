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
    words = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    tokens = [word for word in words if word not in STOPWORDS]
    return tokens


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
    # idf(token) = log(1 + (N - df + 0.5) / (df + 0.5))
    idf = {}
    for token, freq in inverse_index.items():
        perfile = len(freq)
        idf[token] = math.log(1 + ((all_docs - perfile + 0.5) / (perfile + 0.5)))

    bm25_index = {
        "inverse_index": inverse_index,
        "docs_length": docs_length,
        "idf": idf,
        "avgdl": avgdl,
        "all_docs": all_docs,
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
        if token not in bm25_index["inverse_index"]:
            continue
        chunks_freq = bm25_index["inverse_index"][token]  # {chunk id: count}
        token_idf = bm25_index["idf"][token]

        for chunk_id, freq in chunks_freq.items():
            chunk_len = bm25_index["docs_length"][chunk_id]
            score = token_idf * (
                (freq * (k1 + 1))
                / (freq + k1 * (1 - b + b * (chunk_len / avgdl)))
            )
            if chunk_id not in scores:
                scores[chunk_id] = score
            else:
                scores[chunk_id] += score

    top_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # Fallback in case fewer than k chunks match the query
    if len(top_sorted) < k:
        k = len(top_sorted)

    result = [top_sorted[x] for x in range(k)]
    return result
