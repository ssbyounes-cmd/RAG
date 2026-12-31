"""Evaluation: recall@k of search results against a ground-truth dataset.

For each ground-truth question, every correct source is compared (IoU on its
character range, same file only) to the top-k retrieved sources and keeps its
best IoU. A source counts as found when that IoU is above 0.05. The recall of
a question is the share of its sources found; the final recall@k is the mean
over all questions.
"""

import json

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def compare(
    r_data: list[MinimalSource], g_data: list[MinimalSource], to_k: list[int]
) -> dict[str, list[float]]:
    """Compute, for each k, the best IoU of every ground-truth source.

    Args:
        r_data: Retrieved sources of a question, best first.
        g_data: Ground-truth sources of the question.
        to_k: Values of k to evaluate (e.g. ``[1, 3, 5, 10]``).

    Returns:
        A dict mapping each k (as a string) to one best-IoU value per
        ground-truth source.
    """
    paths = [chunk.file_path for chunk in r_data]
    results: dict[str, list[float]] = {str(k): [] for k in to_k}
    for g_chunk in g_data:
        for k in to_k:
            if g_chunk.file_path not in paths:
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
                    iou = intersect / union if union > 0 else 0.0

                    if best_match < iou:
                        best_match = iou

            results[str(k)].append(best_match)
    return results


def evaluate_results(
    student_search_results_path: str, dataset_path: str
) -> None:
    """Print recall@1/3/5/10 of search results against a ground truth.

    Args:
        student_search_results_path: JSON file of search results
            (:class:`StudentSearchResults`).
        dataset_path: JSON file of the ground-truth dataset
            (answered questions).
    """
    with open(student_search_results_path, "r") as f:
        s_results = json.load(f)
    with open(dataset_path, "r") as f:
        ground_truth = json.load(f)

    question_iou = {}

    data_ground = RagDataset(**ground_truth).rag_questions
    data_result = StudentSearchResults(**s_results).search_results
    
    is_valid = all(isinstance(q, AnsweredQuestion) and q.sources for q in data_ground)
    if not is_valid or not data_result or not data_ground:
        raise ValueError("Need a valid non-empty search results and answered dataset.")
    

    ks = [1, 3, 5, 10]

    for r_query in data_result:
        for g_query in data_ground:
            if g_query.question_id == r_query.question_id:
                results = compare(r_query.retrieved_sources, g_query.sources, ks)
                question_iou[g_query.question_id] = results
                break
        else:
            raise KeyError(
                f"Question ID {r_query.question_id} not found in ground-truth dataset."
            )

    total_query = len(question_iou)

    # Per question: share of sources with IoU > 0.05 (in %), summed here
    recalls = {f"recall@{k}": 0.0 for k in ks}
    for results in question_iou.values():
        for k in ks:
            ious = results[str(k)]
            recalls[f"recall@{k}"] += (
                sum(1 for result in ious if result > 0.05) / len(ious)
            ) * 100

    # Average over all questions
    for name in recalls:
        recalls[name] /= total_query

    src_gcount = sum(1 for q in data_ground if q.sources)
    src_rcount = sum(1 for q in data_result if q.retrieved_sources)

    print("Student data is valid: True")
    print(f"Total number of questions: {total_query}")
    print(f"Total number of questions with sources: {src_gcount}")
    print(f"Total number of questions with student sources: {src_rcount}")
    print()
    print("🎯 Evaluation Results")
    print("========================================")
    print(f"📊 Questions evaluated: {len(question_iou)}")
    for name, value in recalls.items():
        print(f"📈 {name.capitalize()}: {value / 100:.3f} ({value:0.1f}%)")
    print(recalls)
