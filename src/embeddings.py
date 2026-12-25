"""Semantic retrieval: sentence embeddings with a lightweight CPU model."""

from functools import lru_cache
import torch
from sentence_transformers import SentenceTransformer, util


class MiniModel:
    """Sentence-embedding model used for the semantic index."""

    def __init__(self, model_name: str):
        """Load the embedding model.

        Args:
            model_name: Name of the sentence-transformers model.
        """
        self.model = SentenceTransformer(model_name)

    def encoder(self, chunks: list[str], show_bar: bool = False) -> torch.Tensor:
        """Embed a list of texts.

        Args:
            chunks: The texts to embed.
            show_bar: Whether to display a progress bar.

        Returns:
            A tensor of shape ``(num_chunks, embedding_dim)`` of normalized
            embeddings, one row per text.
        """
        return self.model.encode(
            chunks, convert_to_tensor=True, show_progress_bar=show_bar,
            batch_size=32, normalize_embeddings=True, device="cuda" if torch.cuda.is_available() else "cpu"
        )

    def retrieve(
        self, query: str, k: int, embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Find the chunks whose embeddings are closest to a query.

        Args:
            query: The search query.
            k: Number of chunks to return.
            embeddings: Chunk embeddings built with :meth:`encoder`.

        Returns:
            The indices of the ``k`` most similar chunks (cosine
            similarity), best first.
        """
        encoded_query = self.encoder([query])
        scores = util.cos_sim(encoded_query, embeddings)
        # Get the indices of the top-k scores. if k is larger, then we will just return all the scores sorted.
        topk = torch.topk(scores[0], k=min(k, scores.shape[1]), sorted=True).indices
        return topk


@lru_cache(maxsize=1)
def get_mini_model() -> MiniModel:
    """Get a cached instance of the MiniModel.

    Returns:
        A MiniModel instance.
    """
    return MiniModel("sentence-transformers/all-MiniLM-L6-v2")