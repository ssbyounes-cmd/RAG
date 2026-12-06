import bm25s
from src.index import build_index
from src.search import single_search, search_data
from src.answer import single_answer, answer_data
from src.evaluate import evaluate_results
from src.models import MinimalSource


class CLI:
    def index(self, max_chunk_size: int = 2000):
        """
        Indexes the files presented using the specified maximum chunk size."""
        build_index(max_chunk_size)

    def search(self, query, k):
        """
        Searches the indexed text files for the specified query and returns the top k results."""
        result = single_search(query, k)
        print(f"Top results for query '{query}':")
        for idx, item in enumerate(result):
            print(f"{idx + 1}. Path: {item.file_path}, First ID: {item.first_character_index}, Last ID: {item.last_character_index}")

    def search_dataset(self, dataset_path: str, k: int, save_directory: str):
        """
        Searches the indexed text files for the queries in the specified dataset and saves
        the top k results to the specified directory."""
        search_data(dataset_path, k, save_directory)
        print(f"Search results saved to {save_directory}")
        
    def answer(self, query: str, k: int):
        """
        Searches the indexed text files for the specified query and returns the top k results.
        Additionally, it generates an answer based on the retrieved results."""
        result = single_search(query, k)
        
        # Generate an answer based on the retrieved results
        answer = single_answer(query, result)
        print(f"\nAnswer based on the retrieved results:\n{answer}")

    def answer_dataset(self, dataset_path: str, k: int, save_directory: str):
        """
        Searches the indexed text files for the queries in the specified dataset and saves
        the generated answers based on the top k results to the specified directory."""
        answer_data(dataset_path, k, save_directory)
        print(f"Answer results saved to {save_directory}")


    def evaluate(self, student_search_results_path: str, dataset_path: str):
        """
        Evaluates the student's search results against the provided dataset and prints the evaluation metrics."""
        evaluate_results(student_search_results_path, dataset_path)
        



