import os
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from loader import score_reference_autoregressive_hf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--question", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--masked", nargs="+", required=True, help="One or more masked contexts")
    args = parser.parse_args()

    cache_dir = os.environ.get("HF_HOME")  # force HF cache to the node-local /tmp if set

    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=cache_dir)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=cache_dir).to("cuda").eval()

    # pad token handling (esp. GPT-2 style)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    if hasattr(mdl, "config"):
        mdl.config.pad_token_id = tok.pad_token_id
    tok.padding_side = "left"

    # tokenize the reference answer (no special tokens)
    ref_ids = tok.encode(args.reference, add_special_tokens=False)

    res = score_reference_autoregressive_hf(
        mdl, tok, args.question, args.masked, ref_ids, answer_tag="Answer:"
    )
    print(res)

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
