from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from loader import score_reference_autoregressive_hf

def main():
    # ~1.1B params, easy to run on a single GH200 GPU
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Prefer bf16 on GH200; fall back to fp16 if needed
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    print(f"Loading {model_name} (dtype={dtype}) …")
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # --- padding setup (GPT-style) ---
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "[PAD]"})
            try:
                mdl.resize_token_embeddings(len(tok))
            except Exception:
                pass
    tok.padding_side = "left"
    try:
        mdl.config.pad_token_id = tok.pad_token_id
    except Exception:
        pass

    mdl.eval()

    # Simple batch test
    question = "Complete the answer."
    masked_inputs = ["[MASKED CTX A]", "[MASKED CTX B]"]

    # Short reference to keep steps/latency manageable
    reference = " the capital is Sacramento"
    ref_ids = tok.encode(reference, add_special_tokens=False)

    # Move model to CUDA explicitly if not using device_map
    if torch.cuda.is_available() and getattr(mdl, "device", torch.device("cpu")).type != "cuda":
        mdl.to("cuda")

    with torch.inference_mode():
        res = score_reference_autoregressive_hf(
            mdl, tok, question, masked_inputs, ref_ids, answer_tag="Answer:"
        )

    print("=== TinyLlama 1.1B results ===")
    print("target_len:", res["target_len"])
    print("avg_logprob:", res["avg_logprob"])
    print("perplexity:", res["perplexity"])
    print("sequence_logprobs:", res["sequence_logprobs"])

    # Optional: quick free VRAM check
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()