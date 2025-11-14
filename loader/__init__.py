# loader/__init__.py

from .models import (
    BaseModel,
    ModelInfo,
    InferenceResult,
    get_model,
)
from .data import (
    list_datasets,
    get_examples,
    get_example_by_id,
)
from .perplexity import (
    score_reference_autoregressive_hf,
    score_reference_autoregressive_vllm,
)
from .utils import device_info, set_seed

# --- Optional vLLM hook (only works inside the vLLM container) ---
try:
    from .models_vllm import VLLMModel

    def get_model_vllm(size: str = "small") -> BaseModel:
        return VLLMModel(size)

except Exception:
    VLLMModel = None

    def get_model_vllm(size: str = "small") -> BaseModel:
        raise RuntimeError(
            "vLLM is not available in this environment. "
            "Run inside the vllm_meng.sif container to use get_model_vllm()."
        )