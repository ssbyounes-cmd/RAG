"""Chunking strategies: one for Python code, one for Markdown / text.

Both work by splitting on a list of separators, ordered from the coarsest
to the finest, and recursing on the pieces that are still too large.
"""


def assimilate(text: list[str], max_size: int) -> list[str]:
    """Combine adjacent chunks if their combined length is less than or equal to max_size.

        Args:
            text: List of text chunks.
            max_size: Maximum allowed length for combined chunks.
        Returns:
            List of text chunks after combining adjacent ones where possible.
    """
    i = 0
    while(i < len(text) - 1):
        if len(text[i] + text[i + 1]) <= max_size:
            combined = text[i] + text[i + 1]
            text[i] = combined
            text.pop(i + 1)
        else:
            i += 1
    return text


def chunk_bymax(text: str, max_size: int) -> list[str]:
    """Split text into chunks of maximum size.

    Args:
        text: The text to split.
        max_size: The maximum size of each chunk.

    Returns:
        A list of text chunks.
    """
    return [text[i:i + max_size] for i in range(0, len(text), max_size)]


def chunk_py(text: str, seps: list[str], max_size: int, i: int=0):
    """Split text into chunks based on a list of separators.

    Args:
        text: The text to split.
        seps: A list of separators to use for splitting.
        max_size: The maximum size of each chunk.
        i: The index of the current separator.

    Returns:
        A list of text chunks.
    """
    chunks = text.split(seps[i])
    chunks = [chunk if c == 0 else seps[i] + chunk for c, chunk in enumerate(chunks)]
    chunks = assimilate(chunks, max_size)

    list_chunks = []
    for chunk in chunks:
        if len(chunk) > max_size and i < len(seps) - 1:
            new_chunk = chunk_py(chunk, seps, max_size, i + 1)
            list_chunks.extend(new_chunk)
        elif len(chunk) > max_size and i >= len(seps) - 1:
            new_chunk = chunk_bymax(chunk, max_size)
            list_chunks.extend(new_chunk)
        else:
            list_chunks.append(chunk)

    return list_chunks


def chunk_txt(text: str, seps: list[str], max_size: int)-> list[str]:
    """Split text into chunks based on a list of separators.

    Args:
        text: The text to split.
        seps: A list of separators to use for splitting.
        max_size: The maximum size of each chunk.

    Returns:
        A list of text chunks.
    """
    for sep in seps:
        chunks = text.split(sep)
        chunks = [chunk if c == 0 else sep + chunk for c, chunk in enumerate(chunks)]

        if all(len(chunk) <= max_size for chunk in chunks):
            break
        if sep == seps[-1]:
            chunks = chunk_bymax(text, max_size)
            break

    return assimilate(chunks, max_size)
