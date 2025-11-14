## Loader API (v0.2)

### What this module does
Connects **data → model inference → scoring (perplexity)** and exposes saved attribution results.  
This module is responsible for:
- Loading model configurations (small, medium, large) using vLLM or Hugging Face.
- Managing datasets and examples for evaluation.
- Computing log-perplexity scores for masked or completed text (mock or real models).
- Retrieving stored attribution results (Shapley & Banzhaf) for visualization.

---

### 🧩 Public APIs
```python
from loader import (
    # models
    get_model,            # (size: "small"|"medium"|"large") -> BaseModel
    # data
    list_datasets,        # () -> List[str]
    get_examples,         # (dataset: str, n: int=10) -> List[Dict]
    get_example_by_id,    # (dataset: str, ex_id: str) -> Dict
    # perplexity
    score_continuation,   # (model, prefix: str, continuation: str) -> Dict
    score_reference_autoregressive_hf,  # (model, tokenizer, question, masked_inputs, reference_token_ids, answer_tag="Answer:") -> Dict
    # results
    get_result_by_id,     # (model_size: str, dataset: str, ex_id: str) -> Dict
)

🧠 New Function: score_reference_autoregressive_hf()

Purpose:
Computes true token-level log probabilities and perplexity for a reference answer using a Hugging Face causal language model (e.g., GPT-2, TinyLlama, Qwen).

Returns:
{
  "avg_logprob": float,             # average per-token log probability
  "perplexity": float,              # exp(–avg_logprob)
  "target_len": int,                # number of predicted tokens
  "sequence_logprobs": List[float]  # per-sequence log probs for each context
}
This function is used in test_loader_hf.py and test_loader_hf_big.py to evaluate models like GPT-2 or TinyLlama.

⚙️ Environment Setup

Before running, make sure everyone uses the shared Hugging Face cache (for faster downloads and group access):

export HF_HOME=/projects/bfoj/.cache/huggingface
export TRANSFORMERS_CACHE=/projects/bfoj/.cache/huggingface
mkdir -p "$HF_HOME"

🚀 Run Tests

1. Mock Loader Test (basic API flow):

module load python/3.11.9
cd /projects/bfoj/AttrLLM
PYTHONPATH=. python3 test_loader.py

## Expected Output:
>>> starting test_loader.py
meta: {'model_size': 'small', 'dataset': 'reasoning', 'ex_id': 'ex1'}
shapley keys: ['token_scores', 'pairwise', 'higher_order']
banzhaf keys: ['token_scores', 'pairwise', 'higher_order']
info: ModelInfo(size='small', name='dummy-small', max_model_len=4096, is_chat=False)
infer: [dummy completion for]: Hello world
>>> success

2. Real HF Model Test (Tiny GPT-2):

PYTHONPATH=. python3 test_loader_hf.py

What it does:
Runs score_reference_autoregressive_hf() on the small GPT-2 model
(sshleifer/tiny-gpt2) to confirm that the perplexity pipeline works.

## Expected Output(approx):

target_len: 3
avg_logprob: -10.82
perplexity: 49892
sequence_logprobs: [-32.45, -32.45]

3. Larger HF Model Test (TinyLlama 1.1B)

PYTHONPATH=. python3 test_loader_hf_big.py

What it does:
Loads a larger model (e.g., TinyLlama/TinyLlama-1.1B-Chat-v1.0) and
computes perplexity on the same reference text for benchmarking.

## Expected Output (approx):

=== TinyLlama 1.1B results ===
target_len: 6
avg_logprob: -5.00
perplexity: 148.95
sequence_logprobs: [-30.22, -29.82]


## Running with vLLM on Delta

# On a GPU node:
export HF_HOME=/tmp/$USER/hfcache
mkdir -p "$HF_HOME"

# 1) vLLM inference smoke test
apptainer exec --writable-tmpfs --nv /projects/bfoj/vllm_meng.sif \
  bash -lc 'export HF_HOME=/tmp/$USER/hfcache; \
            cd /projects/bfoj/AttrLLM; \
            PYTHONPATH=. python3 test_vllm_infer.py'

# 2) integration test (HF + vLLM)          
apptainer exec --writable-tmpfs --nv /projects/bfoj/vllm_meng.sif \
  bash -lc 'export HF_HOME=/tmp/$USER/hfcache; \
            cd /projects/bfoj/AttrLLM; \
            PYTHONPATH=. python3 test_integration.py' | tee test_integration.log


[ loader/data.py ]
      │
      │  (examples: id, context, prompt)
      ▼
[ test_integration.py / other callers ]
      │
      ├──► HF path (for teacher-forced scoring)
      │       │
      │       ▼
      │   [transformers model + tokenizer]
      │       │
      │       └──► score_reference_autoregressive_hf(...)
      │               (in loader/perplexity.py)
      │               → avg_logprob, perplexity, sequence_logprobs
      │
      └──► vLLM path (for both scoring + generation)
              │
              ▼
         [loader/models_vllm.VLLMModel]
              │
              ├──► infer(...)  → InferenceResult(text, token_ids, logprobs)
              │
              └──► score_reference_autoregressive_vllm(...)
                      (in loader/perplexity.py)
                      → avg_logprob, perplexity, sequence_logprobs