import bm25s
from src.index import build_index
from src.search import search, search_data
from src.models import MinimalSource


class CLI:
    def index(self, max_chunk_size: int = 2000):
        """
        Indexes the files presented using the specified maximum chunk size."""
        build_index(max_chunk_size)

    def search(self, query, k):
        """
        Searches the indexed text files for the specified query and returns the top k results."""
        result = search(query, k)
        print(f"Top {k} results for query '{query}':")
        for idx, item in enumerate(result):
            print(f"{idx + 1}. Path: {item.file_path}, First ID: {item.first_character_index}, Last ID: {item.last_character_index}")

    def search_dataset(self, dataset_path: str, k: int, save_directory: str):
        """
        Searches the indexed text files for the queries in the specified dataset and saves
        the top k results to the specified directory."""
        search_data(dataset_path, k, save_directory)
        
    def answer(self, query: str, k: int):
        """
        Searches the indexed text files for the specified query and returns the top k results.
        Additionally, it generates an answer based on the retrieved results."""
        result = search(query, k)
        
        # Generate an answer based on the retrieved results
        answer = self.generate_answer(query, result)
        print(f"\nAnswer based on the retrieved results:\n{answer}")
