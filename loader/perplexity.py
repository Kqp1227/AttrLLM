import math
from typing import Callable, List, Dict, Any
from .models import BaseModel
import numpy as np
import torch
import torch.nn.functional as F

# Signature: (question, context, answer_tag, reference_text) -> full_prompt_str
PromptFormatter = Callable[[str, str, str, str], str]


def default_prompt_formatter(
    question: str,
    context: str,
    answer_tag: str,
    reference_text: str,
) -> str:
    """
    Basic prompt layout used by default.

    You can override this via the `prompt_formatter` argument if a
    specific model needs a different template (e.g., chat template).
    """
    return f"{question}\nContext: {context}\n{answer_tag} {reference_text}"

def _toy_logprobs(text: str) -> List[float]:
    # Fake per-token logprobs: longer text ⇒ slightly lower (more negative) logprobs
    toks = text.split()
    if not toks:
        return []
    base = -1.2
    penalty = -0.05 * max(0, len(toks) - 5)
    return [base + penalty for _ in toks]

def score_continuation(model: BaseModel, prefix: str, continuation: str) -> Dict[str, Any]:
    """
    MOCK scorer (for now).
    Returns avg_logprob, perplexity, per_token list, and target_len.
    Replace with real model logprobs later.
    """
    per_token = _toy_logprobs(continuation)
    if not per_token:
        return {"avg_logprob": float("-inf"), "perplexity": float("inf"), "per_token": [], "target_len": 0}
    avg_lp = sum(per_token) / len(per_token)
    ppl = math.exp(-avg_lp)
    return {
        "avg_logprob": avg_lp,
        "perplexity": ppl,
        "per_token": per_token,
        "target_len": len(per_token),
    }

# --- Real (teacher-forced) scorer using Hugging Face generate() ---
def score_reference_autoregressive_hf(
    model,                 # HF AutoModelForCausalLM (on CUDA or CPU)
    tokenizer,             # matching HF tokenizer
    question: str,         # e.g., "Count the number of r's in strawberry."
    masked_inputs: List[str],  # batch of masked contexts (strings)
    reference_token_ids: List[int],  # tokenized reference answer ids
    *,
    answer_tag: str = "Answer:",
    prompt_formatter: PromptFormatter = default_prompt_formatter,
) -> Dict[str, Any]:
    """
    Teacher-forced next-token log-probs of the reference answer across a batch of masked contexts.
    Returns:
      {
        "avg_logprob": float,             # mean over tokens, then mean over batch
        "perplexity": float,              # exp(-avg_logprob)
        "target_len": int,                # number of next-token steps (len(ref_ids)-1)
        "sequence_logprobs": List[float]  # total logprob per masked input (len= batch)
      }
    """
    # --- ensure tokenizer/model have a pad token ---
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            # only call if model is an HF CausalLM with embeddings
            try:
                model.resize_token_embeddings(len(tokenizer))
            except Exception:
                pass
    tokenizer.padding_side = "left"
    try:
        model.config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass
    B = len(masked_inputs)
    # We will accumulate total log-prob of the reference per masked input
    batch_seq_logprobs = np.zeros(B, dtype=np.float64)

    T = max(0, len(reference_token_ids) - 1)  # number of next-token predictions
    if T == 0:
        return {
            "avg_logprob": float("-inf"),
            "perplexity": float("inf"),
            "target_len": 0,
            "sequence_logprobs": batch_seq_logprobs.tolist(),
        }

    for j in range(T):
        # Reference prefix up to and including token j
        prefix_ids = reference_token_ids[: j + 1]
        # Decode the entire prefix to keep spacing/special-tokens consistent
        prefix_str = tokenizer.decode(prefix_ids, skip_special_tokens=False)

        # Build prompts for this step
        prompts = [
            prompt_formatter(question, ctx, answer_tag, prefix_str)
            for ctx in masked_inputs
        ]

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(model.device)

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=1,                 # predict exactly one next token
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # out["scores"] is a list (len = #new tokens = 1) of logits [batch, vocab]
        logits = torch.stack(out["scores"]).swapaxes(0, 1)[:, 0, :]   # (B, V)
        logprobs = F.log_softmax(logits, dim=-1)

        target_next_id = reference_token_ids[j + 1]
        step_lp = logprobs[:, target_next_id].detach().cpu().numpy()  # (B,)

        batch_seq_logprobs += step_lp

        # clean up to keep memory low
        del inputs, out, logits, logprobs

    # Average over tokens, then average across the batch
    avg_lp = float((batch_seq_logprobs / T).mean())
    ppl = math.exp(-avg_lp)

    return {
        "avg_logprob": avg_lp,
        "perplexity": ppl,
        "target_len": T,
        "sequence_logprobs": batch_seq_logprobs.tolist(),
    }

# --- Real (teacher-forced) scorer using vLLM generate() ---
def score_reference_autoregressive_vllm(
    vllm_model,              # your loader.VLLMModel instance
    question: str,
    masked_inputs: List[str],
    reference_text: str,     # e.g., " The answer is 3."
    *,
    answer_tag: str = "Answer:",
    prompt_formatter: PromptFormatter = default_prompt_formatter,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    vLLM-native teacher-forced perplexity over a *given* reference answer.

    For each masked context:
      1) Build a full prompt using `prompt_formatter(question, context, answer_tag, reference_text)`.
      2) Ask vLLM for *prompt* logprobs (no new tokens).
      3) Slice out the part of the prompt that corresponds to the reference answer.
      4) Aggregate per-token logprobs over that slice, like HF version.

    Returns a dict like the HF scorer:
      {
        "avg_logprob": float,
        "perplexity": float,
        "target_len": int,
        "sequence_logprobs": List[float],  # one per masked input
      }
    """
    # 1) Get underlying vLLM engine & tokenizer
    if not hasattr(vllm_model, "llm"):
        raise TypeError("score_reference_autoregressive_vllm expects a VLLMModel with .llm")

    llm = vllm_model.llm
    try:
        tokenizer = llm.get_tokenizer()
    except Exception as e:
        raise RuntimeError("Could not access vLLM tokenizer; check vLLM version / API") from e

    B = len(masked_inputs)
    if B == 0:
        return {
            "avg_logprob": float("-inf"),
            "perplexity": float("inf"),
            "target_len": 0,
            "sequence_logprobs": [],
        }

    # 2) For simplicity, do per-example scoring (B is small in our datasets)
    per_seq_logprobs: List[float] = []
    ref_token_count = None  # will be set from first example

    from vllm import SamplingParams

    for ctx in masked_inputs:
        # (a) Build two prompts:
        #   - base prompt without reference text
        #   - full prompt with reference text appended
        base_prompt = prompt_formatter(question, ctx, answer_tag, "")
        full_prompt = prompt_formatter(question, ctx, answer_tag, reference_text)

        # (b) Tokenize both so we know which part of the prompt is "reference"
        base_ids = tokenizer(base_prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_prompt, add_special_tokens=False)["input_ids"]

        # Safety check
        if not full_ids or len(full_ids) <= len(base_ids):
            # Something is off; skip with -inf
            per_seq_logprobs.append(float("-inf"))
            continue

        ref_ids = full_ids[len(base_ids):]  # the tokens we care about
        if ref_token_count is None:
            ref_token_count = len(ref_ids)
        else:
            # all examples should have same reference length for cleaner averaging;
            # if not, we just trust the first (you can relax this later if needed).
            if len(ref_ids) != ref_token_count:
                # Fallback: use the min length across examples
                L = min(ref_token_count, len(ref_ids))
                ref_ids = ref_ids[:L]
                ref_token_count = L

        # (c) Ask vLLM for prompt logprobs (no new tokens generated)
        sp = SamplingParams(
            max_tokens=1,        #  must be at least 1 for vLLM
            temperature=0.0,
            top_p=1.0,
            logprobs=0,
            prompt_logprobs=1,   # we only care about prompt logprobs
        )

        req_out = llm.generate([full_prompt], sp)[0]

        # vLLM returns per-prompt-token logprobs; exact field name may vary by version.
        # Expected shape: list[dict[token_id -> logprob]] with length == len(full_ids)
        prompt_logprobs = getattr(req_out, "prompt_logprobs", None)
        if prompt_logprobs is None:
            # Some versions may expose `req_out.outputs[0].logprobs` instead;
            # for now, fail loudly so we notice.
            raise RuntimeError(
                "req_out.prompt_logprobs is None. Adjust this function to match your vLLM version."
            )

        # --- align vLLM prompt_logprobs with our tokenization ---
        # vLLM often adds a BOS token, so prompt_logprobs can be 1 longer.
        if len(prompt_logprobs) == len(full_ids) + 1:
            # drop the BOS position at the start
            prompt_logprobs = prompt_logprobs[1:]
        elif len(prompt_logprobs) != len(full_ids):
            # fallback: truncate both to the same min length (very defensive)
            L = min(len(prompt_logprobs), len(full_ids))
            print(
                f"[score_reference_autoregressive_vllm] length mismatch "
                f"(plps={len(prompt_logprobs)}, toks={len(full_ids)}), truncating to {L}"
            )
            prompt_logprobs = prompt_logprobs[:L]
            full_ids = full_ids[:L]

        # (d) Walk over the reference segment and pick the logprob of each reference token
        #     from the dict for that position. If it's not in top-k, fall back to a floor.
        seq_lp = 0.0
        for offset, token_id in enumerate(ref_ids):
            idx = len(base_ids) + offset  # index in full sequence
            cand_dict = prompt_logprobs[idx] or {}

            def to_float(v):
                # v might be a Logprob object or a raw float
                return float(getattr(v, "logprob", v))

            if token_id in cand_dict:
                token_lp = to_float(cand_dict[token_id])
            else:
                # If the true token isn't in top-k, approximate with a lower bound
                if cand_dict:
                    floor = min(to_float(v) for v in cand_dict.values())
                    token_lp = floor - 5.0
                else:
                    token_lp = -20.0
            seq_lp += token_lp

        per_seq_logprobs.append(seq_lp)

    # (e) Aggregate over examples
    arr = np.array(per_seq_logprobs, dtype=np.float64)
    T = int(ref_token_count or 0)
    if T == 0:
        return {
            "avg_logprob": float("-inf"),
            "perplexity": float("inf"),
            "target_len": 0,
            "sequence_logprobs": per_seq_logprobs,
        }

    avg_lp = float((arr / T).mean())
    ppl = math.exp(-avg_lp)

    return {
        "avg_logprob": avg_lp,
        "perplexity": ppl,
        "target_len": T,
        "sequence_logprobs": per_seq_logprobs,
    }