from src.parser import parse_files
from src.llm import Mini_Model
import torch
import json
import os
from src.bm25 import index


# only apply for code files
def prep(text: str) -> str:
    # text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)  # camelCase -> camel Case
    # text = text.replace("_", " ")                          # snake_case -> snake case
    return text



def build_index(max_chunk_size):
    # chunking
    corpus = parse_files("data/raw", max_chunk_size)  # Parsing the files in the specified path and creating a corpus of text chunks

    # Lexical indexing
    bm25_index = index(corpus)
    
    # Semantic indexing
    model = Mini_Model("sentence-transformers/all-MiniLM-L6-v2")

    embeddings = model.encoder([chunk["source"]["file_path"].split("/")[-1] + " " + chunk["text"] for chunk in corpus], True)
    
    # saving files
    os.makedirs("data/processed", exist_ok=True)
    torch.save(embeddings, "data/processed/minimodel_embeddings.pt")

    with open("data/processed/bm25_index.json", "w") as f:
        json.dump(bm25_index, f, indent=4)

    with open("data/processed/chunks.json", "w") as f:
       json.dump([{"text": chunk["text"], "source": chunk["source"]} for chunk in corpus], f, indent=4)













    # just in case I want to revert to bm25 to compare
    # all_chunks = [prep(chunk["text"]) for chunk in corpus]
    # corpus_tokens = bm25s.tokenize(all_chunks, show_progress=True, stopwords="en")  # Tokenizing the chunks of text in the corpus
    # retriever = bm25s.BM25(corpus=corpus)
    # retriever.index(corpus_tokens)
    # retriever.save("data/processed/")