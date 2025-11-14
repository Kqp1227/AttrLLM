from typing import Dict

def get_result_by_id(model_size: str, dataset: str, ex_id: str) -> Dict:
    """
    Retrieve saved interaction results (e.g., from Attribution) for a datapoint.
    Expected to return both Shapley and Banzhaf (and their interactions) as JSON-like dict.

    Args:
        model_size: "small" | "medium" | "large"
        dataset: dataset name (e.g., "reasoning")
        ex_id: example id (e.g., "ex1")

    Returns (example schema):
    {
      "meta": {"model_size": "small", "dataset": "reasoning", "ex_id": "ex1"},
      "shapley": { "token_scores": {...}, "pairwise": {...}, "higher_order": {...} },
      "banzhaf": { "token_scores": {...}, "pairwise": {...}, "higher_order": {...} }
    }
    """
    # TODO: replace with real storage lookup (e.g., read from JSON file on disk)
    # For now, return a tiny mock so others can integrate immediately.
    return {
        "meta": {"model_size": model_size, "dataset": dataset, "ex_id": ex_id},
        "shapley": {
            "token_scores": {"the": 0.12, "cat": 0.45},
            "pairwise": {("the", "cat"): 0.08},
            "higher_order": {}
        },
        "banzhaf": {
            "token_scores": {"the": 0.10, "cat": 0.40},
            "pairwise": {("the", "cat"): 0.06},
            "higher_order": {}
        }
    }