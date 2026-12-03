from src.models import MinimalSource, RagDataset, MinimalAnswer, StudentSearchResultsAndAnswer
from src.search import single_search, load_index
from src.llm import LLM_Model
import json

def single_answer(query: str, chunks_source: list[MinimalSource]):
    with open("data/processed/chunks.json", "r") as f:
        chunks: list[dict] = json.load(f)

    target_chunks = [chunk["text"] for chunk in chunks if MinimalSource(**chunk["source"]) in chunks_source]

    llm = LLM_Model("Qwen/Qwen3-0.6B")
    return llm.generate(query, target_chunks)


def answer_data(dataset_path: str, k: int, save_directory: str):
    with open(dataset_path, "r") as f:
        all_query = json.load(f)
    files = load_index()
    
    ragdata = RagDataset(**all_query)
    result: list[MinimalAnswer] = []
    for query in ragdata.rag_questions:
        question_id = query.question_id
        question = query.question
        minsrc = single_search(question, k, files)
        answer = single_answer(question, minsrc)
        result.append(
        MinimalAnswer(question_id=question_id,
                      question=question,
                      retrieved_sources=minsrc,
                      answer=answer))
     
    with open(save_directory + "answer_results.json", "w") as f:
        json.dump(StudentSearchResultsAndAnswer(search_results=result, k=k).model_dump(), f, indent=4)



    # goal is to save a json in which we can unpack StudentSearchResultsAndAnswer(list[MinimalAnswer], k)  




# class MinimalSearchResults(BaseModel):
#     question_id: str
#     question: str
#     retrieved_sources: List[MinimalSource]


# class MinimalAnswer(MinimalSearchResults):
#     answer: str

