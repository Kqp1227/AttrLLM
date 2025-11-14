# loader/models_vllm.py
from typing import List, Optional
import os
from vllm import LLM, SamplingParams
from .models import BaseModel, ModelInfo, InferenceResult

class VLLMModel(BaseModel):
    def __init__(self, size: str = "small"):
        # choose model by size if you want later; for now same tiny chat model
        self.model_name = (
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0" if size == "small"
            else "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        )
        self._info = ModelInfo(
            size=size,
            name=self.model_name,
            max_model_len=8192,
            is_chat=True,
        )
        self.llm = LLM(
            model=self.model_name,
            tensor_parallel_size=1,
            download_dir=os.environ.get("HF_HOME"),  # uses node-local or project cache
            disable_log_stats=True,
        )

    def info(self) -> ModelInfo:
        return self._info

    def infer(
        self,
        prompts: List[str],
        *,
        max_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.95,
        logprobs: Optional[int] = None,
        stop: Optional[List[str]] = None,
    ) -> List[InferenceResult]:
        # Build vLLM sampling params
        sp = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
            # enable per-token logprobs when requested
            logprobs=(logprobs or 0),
        )

        # Run generation
        outs = self.llm.generate(prompts, sp)

        # Convert vLLM outputs → our InferenceResult
        results: List[InferenceResult] = []
        for req_out in outs:
            o = req_out.outputs[0]  # first/only hypothesis

            # Try to extract chosen-token logprobs (vLLM versions differ slightly)
            chosen_token_logprobs = None
            if logprobs:
                try:
                    # newer vLLM: o.logprobs is a list[float]
                    chosen_token_logprobs = list(o.logprobs) if o.logprobs is not None else None
                except Exception:
                    try:
                        # fallback: list of objects with .logprob
                        chosen_token_logprobs = [lp.logprob for lp in (o.logprobs or [])]
                    except Exception:
                        chosen_token_logprobs = None

            results.append(
                InferenceResult(
                    prompt=req_out.prompt,
                    text=o.text,
                    token_ids=getattr(o, "token_ids", None) or [],
                    logprobs=chosen_token_logprobs,
                )
            )

        return results