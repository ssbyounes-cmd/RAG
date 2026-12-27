"""Command-line interface of the RAG pipeline (exposed with Python Fire)."""

from typing import Any

# Data locations
RAW_DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
BM25_INDEX_PATH = f"{PROCESSED_DIR}/bm25_index.json"
CHUNKS_PATH = f"{PROCESSED_DIR}/chunks.json"
EMBEDDINGS_PATH = f"{PROCESSED_DIR}/minimodel_embeddings.pt"

# Separators
TEXT_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", " "]
PYTHON_SEPARATORS = ["\nclass ", "\ndef ", "\n    def ", "\n\n", "\n", " "]


def parse_int(arg: Any):
    """Parse an argument as an integer.

    Args:
        arg: The argument to parse.
    
    Returns:
        The parsed integer.

    Raises:
        ValueError: If the argument cannot be parsed as an integer.
    """

    if isinstance(arg, int):
        return int(arg)
    else:
        raise ValueError(f"{arg} is not of type int. Please provide a valid argument.")


class CLI:
    """Commands of the pipeline: index, search, answer and evaluate."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """Index the files of ``data/raw`` with the given maximum chunk size.

        Args:
            max_chunk_size: Maximum chunk length in characters.
        """
        max_chunk_size = parse_int(max_chunk_size)

        from src.index import build_index
        build_index(max_chunk_size)

    def search(self, query: str, k: int) -> None:
        """Print the top-k sources of the index for a single query.

        Args:
            query: The search query.
            k: Number of sources to return.
        """
        query, k = str(query), parse_int(k)

        from src.search import single_search
        result = single_search(query, k)
        if not result:
            print(f"Query is empty. No results found.")
            return
        print(f"Top results for query '{query}':")
        for idx, item in enumerate(result):
            print(
                f"{idx + 1}. Path: {item.file_path}, "
                f"First ID: {item.first_character_index}, "
                f"Last ID: {item.last_character_index}"
            )

    def search_dataset(
        self, dataset_path: str, k: int, save_directory: str
    ) -> None:
        """Search every question of a dataset and save the top-k results.

        Args:
            dataset_path: Path of the questions JSON file.
            k: Number of sources to retrieve per question.
            save_directory: Directory where the results are saved.
        """
        dataset_path = str(dataset_path)
        save_directory = str(save_directory)
        k = parse_int(k)

        from src.search import search_data
        search_data(dataset_path, k, save_directory)
        print(f"Search results saved to {save_directory}")

    def answer(self, query: str, k: int) -> None:
        """Retrieve the top-k sources for a query and print a generated answer.

        Args:
            query: The question to answer.
            k: Number of sources used as context.
        """
        k, query = parse_int(k), str(query)

        from src.search import single_search
        result = single_search(query, k)

        from src.answer import single_answer
        answer = single_answer(query, result)
        print(f"\nAnswer based on the retrieved results:\n{answer}")

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Search and answer every question of a dataset and save the results.
        
        Args:
            student_search_results_path: JSON file of search results.
            save_directory: Directory where the results are saved.
        """
        student_search_results_path = str(student_search_results_path)
        save_directory = str(save_directory)

        from src.answer import answer_data
        answer_data(student_search_results_path, save_directory)
        print(f"Answer results saved to {save_directory}")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Print the recall@k of search results against a ground truth.

        Args:
            student_search_results_path: JSON file of search results.
            dataset_path: JSON file of the ground-truth dataset.
        """
        student_search_results_path = str(student_search_results_path)
        dataset_path = str(dataset_path)

        from src.evaluate import evaluate_results
        evaluate_results(student_search_results_path, dataset_path)
