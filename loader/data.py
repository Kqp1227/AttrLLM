from typing import List, Dict

_SAMPLE_DATA: Dict[str, List[Dict[str, str]]] = {
    "reasoning": [
        {
            "id": "example_1",
            "context": "",
            "prompt": "Count the number of r's in strawberry.",
        },
        {
            "id": "example_2",
            "context": "",
            "prompt": "What is the capital of California?",
        },
    ],
    "math": [
        {
            "id": "example_1",
            "context": "",
            "prompt": "Differentiate y = x ln x.",
        },
        {
            "id": "example_2",
            "context": "",
            "prompt": "Compute the derivative of x^3 + 2x.",
        },
    ],
    "commonsense": [
        {
            "id": "example_1",
            "context": "",
            "prompt": (
                "You receive a new credit card in what? "
                "A) paycheck B) restaurant C) wallet D) envelope E) purse"
            ),
        },
    ],
}

def list_datasets() -> List[str]:
    return sorted(_SAMPLE_DATA.keys())

def get_examples(dataset: str, n: int = 10) -> List[Dict[str, str]]:
    if dataset not in _SAMPLE_DATA:
        raise KeyError(f"Unknown dataset: {dataset}")
    return _SAMPLE_DATA[dataset][:n]

def get_example_by_id(dataset: str, ex_id: str) -> Dict[str, str]:
    if dataset not in _SAMPLE_DATA:
        raise KeyError(f"Unknown dataset: {dataset}")
    for ex in _SAMPLE_DATA[dataset]:
        if ex["id"] == ex_id:
            return ex
    raise KeyError(f"Example id '{ex_id}' not found in dataset '{dataset}'")