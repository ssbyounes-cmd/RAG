"""Chunking strategies: one for Python code, one for Markdown / text.

Both work by splitting on a list of separators, ordered from the coarsest
to the finest, and recursing on the pieces that are still too large.
"""


class PythonSplitter:
    """Chunking strategy for Python source files."""

    @staticmethod
    def chunk_max(text: str, max_size: int) -> list[str]:
        """Hard-slice a text into pieces of at most ``max_size`` characters.

        Last resort when no separator can split a piece any further.

        Args:
            text: The text to slice.
            max_size: Maximum length of each piece.

        Returns:
            The consecutive pieces (empty if ``text`` already fits).
        """
        static_chunk = []
        if len(text) > max_size:
            current, rest = text[:max_size], text[max_size:]
            static_chunk.append(current)
            if len(rest) > max_size:
                static_chunk.extend(PythonSplitter.chunk_max(rest, max_size))
            else:
                static_chunk.append(rest)
        return static_chunk

    @staticmethod
    def final_merge(chunks: list[str], max_size: int) -> list[str]:
        """Glue neighbouring chunks together while they fit in ``max_size``.

        Args:
            chunks: Consecutive chunks (modified in place).
            max_size: Maximum length of a merged chunk.

        Returns:
            The merged chunks.
        """
        i = 0
        while i < len(chunks) - 1:
            new_chunk = chunks[i] + chunks[i + 1]
            if len(new_chunk) > max_size:
                i += 1
                continue
            chunks.pop(i + 1)
            chunks[i] = new_chunk
        return chunks

    @staticmethod
    def chunker(
        text: str, seps: list[str], max_size: int, i: int = 0
    ) -> list[str]:
        """Split a text recursively on ``seps`` into chunks <= ``max_size``.

        Splits on ``seps[i]`` (keeping the separator at the start of each
        piece), merges small neighbours, then recurses with the next
        separator on pieces that are still too large. When the separators
        are exhausted the piece is sliced with :meth:`chunk_max`.

        Args:
            text: The text to split.
            seps: Separators, from the coarsest to the finest.
            max_size: Maximum chunk length.
            i: Index of the separator currently used.

        Returns:
            The chunks, in order.
        """
        result = []
        sep_start = text.startswith(seps[i])

        chunks = text.split(seps[i])

        chunks = [
            chunk if (idx == 0 and not sep_start) else seps[i] + chunk
            for idx, chunk in enumerate(chunks)
        ]

        chunks = PythonSplitter.final_merge(chunks, max_size)

        for chunk in chunks:
            if len(chunk) > max_size and i + 1 < len(seps):
                result.extend(
                    PythonSplitter.chunker(chunk, seps, max_size, i + 1)
                )
            elif len(chunk) > max_size and i + 1 == len(seps):
                result.extend(PythonSplitter.chunk_max(chunk, max_size))
            else:
                result.append(chunk)

        return result


class TextSplitter:
    """Chunking strategy for Markdown and plain text files."""

    @staticmethod
    def textmd_chunker(text: str, seps: list[str], max_size: int) -> list[str]:
        """Split a text on the first separator that yields small enough pieces.

        Tries each separator in order and keeps the first one for which every
        piece fits in ``max_size``. Pieces are then merged greedily. If any
        piece is still too large, the oversized ones are hard-sliced instead.

        Args:
            text: The text to split.
            seps: Candidate separators, from the coarsest to the finest.
            max_size: Maximum chunk length.

        Returns:
            The chunks, in order.
        """
        result = []
        sep_check = False
        for sep in seps:
            chunks = text.split(sep)
            if all(len(chunk) <= max_size for chunk in chunks):
                sep_check = text.startswith(sep)
                break

        chunks = [
            c if (i == 0 and not sep_check) else sep + c
            for i, c in enumerate(chunks)
        ]

        for chunk in chunks:
            if result and len(chunk + result[-1]) <= max_size:
                result[-1] = result[-1] + chunk
            else:
                result.append(chunk)

        # force slicing with max_size if necessary and overwrite result
        if any(len(chunk) > max_size for chunk in chunks):
            result = []
            for chunk in chunks:
                if len(chunk) > max_size:
                    result.extend(PythonSplitter.chunk_max(chunk, max_size))
                else:
                    result.append(chunk)

        return result
