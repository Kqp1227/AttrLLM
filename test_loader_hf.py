from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from loader import score_reference_autoregressive_hf

def main():
    model_name = "sshleifer/tiny-gpt2"
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name)

    # --- padding fixes for GPT-2 style tokenizers ---
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "[PAD]"})
            mdl.resize_token_embeddings(len(tok))
    tok.padding_side = "left"               # safer for causal LM one-step gen
    mdl.config.pad_token_id = tok.pad_token_id

    mdl.to("cpu").eval()

    question = "Complete the answer."
    masked_inputs = ["[MASKED CTX A]", "[MASKED CTX B]"]
    reference = " the capital is Sacramento"
    ref_ids = tok.encode(reference, add_special_tokens=False)

    res = score_reference_autoregressive_hf(
        mdl, tok, question, masked_inputs, ref_ids, answer_tag="Answer:"
    )
    print("target_len:", res["target_len"])
    print("avg_logprob:", res["avg_logprob"])
    print("perplexity:", res["perplexity"])
    print("sequence_logprobs:", res["sequence_logprobs"])

if __name__ == "__main__":
    main()