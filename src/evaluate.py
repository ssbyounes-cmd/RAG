import json
from src.models import RagDataset, MinimalSource, StudentSearchResults, MinimalSearchResults



def compare(r_data: list[MinimalSource], g_data: list[MinimalSource], to_k: list) -> float:
    paths = [chunk.file_path for chunk in r_data]
    results = {str(k): [] for k in to_k}
    for g_chunk in g_data:
        for k in to_k:
            if g_chunk.file_path not in paths: # file path incorrect
                results[str(k)].append(0.0)
                continue
            fg_idx = g_chunk.first_character_index
            lg_idx = g_chunk.last_character_index
            best_match = 0.0
            for i, r_chunk in enumerate(r_data):
                if i == k:
                    break
                if r_chunk.file_path == g_chunk.file_path:

                    fr_idx = r_chunk.first_character_index
                    lr_idx = r_chunk.last_character_index

                    intersect = min(lg_idx, lr_idx) - max(fg_idx, fr_idx)
                    union = max(lg_idx, lr_idx) - min(fg_idx, fr_idx)
                    iou = intersect/union
        
                    if intersect > 0 and best_match < iou: # intersection exist
                        best_match = iou
                
    
            results[str(k)].append(best_match) # appending
    return results
        




def evaluate_results(student_search_results_path: str, dataset_path: str):
    with open(student_search_results_path, "r") as f:
        s_results = json.load(f)
    with open(dataset_path, "r") as f:
        ground_truth = json.load(f)

    question_iou = {}

    data_ground = RagDataset(**ground_truth).rag_questions
    data_result = StudentSearchResults(**s_results).search_results

    k = [1,3,5,10]

    for g_query in data_ground:
        for r_query in data_result:
            if g_query.question_id == r_query.question_id:
                results = compare(r_query.retrieved_sources, g_query.sources, k)
                question_iou[g_query.question_id] = results

    total_query = len(question_iou)

    # Recall 1
    recalls = {f"recall@{k}": 0.0 for k in k}
    for results in question_iou.values():
        recalls["recall@1"] += ((sum(1 for result in results["1"] if result > 0.05) / len(results["1"])) * 100)
        recalls["recall@3"] += ((sum(1 for result in results["3"] if result > 0.05) / len(results["3"])) * 100)
        recalls["recall@5"] += ((sum(1 for result in results["5"] if result > 0.05) / len(results["5"])) * 100)
        recalls["recall@10"] += ((sum(1 for result in results["10"] if result > 0.05) / len(results["10"])) * 100)

    recalls["recall@1"] /= total_query
    recalls["recall@3"] /= total_query
    recalls["recall@5"] /= total_query
    recalls["recall@10"] /= total_query
    

        

    










    src_gcount = sum(1 for x in data_ground if x.sources)
    src_rcount = sum(1 for x in data_result if x.retrieved_sources)

    print("Student data is valid: True")
    print(f"Total number of questions: {total_query}")
    print(f"Total number of questions with sources: {src_gcount}")
    print(f"Total number of questions with student sources: {src_rcount}")
    print()
    print("🎯 Evaluation Results")
    print("========================================")
    print(f"📊 Questions evaluated: {len(question_iou)}")
    for k, v in recalls.items():
        print(f"📈 {k.capitalize()}: {v/100:.3f} ({v:0.1f}%)") # what does .3f do ?
    print(recalls)

    # to be continued..



# We loop through ground dataset. For every query there may be a list of sources.
# We match the query in the retrieved dataset and also pick their k list of sources. (k = [1,3,5,10])
# for each query we must count an IoU value. It is the result of taking one ground truth chunk and count IoU with all the retrieved chunks and pick the best IoU. We do this for all ground truth sources that exist. Output is a list of IoU []

# {query: [IoU]}  Recalls are how many IoU are valid per query {query: X%}  the X percentage is IoU that are > 0.05 / len(IoU) 
# Now that we have each query score we just gather all the percentages and divide them by len the all queries. It will give the final Recall score



    
    
