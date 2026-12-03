import json
from src.models import RagDataset, MinimalSource, StudentSearchResults, MinimalSearchResults



def compare(r_data: list[MinimalSource], g_data: list[MinimalSource]) -> float:
    paths = [chunk.file_path for chunk in r_data]
    results = []
    for g_chunk in g_data:
        if g_chunk.file_path not in paths: # file path incorrect
            results.append(0.0)
            continue
        fg_idx = g_chunk.first_character_index
        lg_idx = g_chunk.last_character_index
        best_match = 0.0
        for r_chunk in r_data:
            if r_chunk.file_path == g_chunk.file_path:

                fr_idx = r_chunk.first_character_index
                lr_idx = r_chunk.last_character_index

                intersect = min(lg_idx, lr_idx) - max(fg_idx, fr_idx)
                union = max(lg_idx, lr_idx) - min(fg_idx, fr_idx)
                iou = intersect/union
    
                if intersect > 0 and best_match < iou: # intersection exist
                    best_match = iou
            
    
        results.append(best_match) # appending
    return results
        




def evaluate_results(student_search_results_path: str, dataset_path: str):
    with open(student_search_results_path, "r") as f:
        s_results = json.load(f)
    with open(dataset_path, "r") as f:
        ground_truth = json.load(f)

    question_iou = {}

    data_ground = RagDataset(**ground_truth).rag_questions
    data_result = StudentSearchResults(**s_results).search_results


    for g_query in data_ground:
        for r_query in data_result:
            if g_query.question_id == r_query.question_id:
                results = compare(r_query.retrieved_sources, g_query.sources)
                question_iou[g_query.question_id] = results


    print(question_iou)


    # to be continued..



# We loop through ground dataset. For every query there may be a list of sources or a single source.
# We match the query in the retrieved dataset and also pick their list of sources.
# for each query we must count an IoU value. It is the result of taking th 
# We take those ground truth sources/single source and c



    
    
