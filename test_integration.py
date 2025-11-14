# /projects/bfoj/AttrLLM/test_integration.py
from loader import (
    get_model_vllm,
    list_datasets, get_examples, get_example_by_id,
    score_reference_autoregressive_hf,
    score_reference_autoregressive_vllm,
    device_info, set_seed,
)
from transformers import AutoTokenizer, AutoModelForCausalLM
from pprint import pprint
import os


def main():
    # Seed for reproducibility
    set_seed(123)

    # 1) Pick an example from the reasoning dataset
    ds = "reasoning"
    ex = get_example_by_id(ds, "example_1")
    question = ex["prompt"]

    # 2) HF teacher-forced scorer (TinyLlama via transformers)
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    cache_dir = os.environ.get("HF_HOME")

    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir
    ).to("cuda").eval()

    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mdl.config.pad_token_id = tok.pad_token_id

    masked_inputs = ["", "(mask removes context)"]
    ref_ids = tok.encode(" The answer is 3.", add_special_tokens=False)

    def llama_chat_formatter(question, context, answer_tag, reference_text):
        user_content = f"{question}\nContext: {context}\n{answer_tag} {reference_text}"
        return tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # === HF perplexity ===
    res_hf = score_reference_autoregressive_hf(
        mdl,
        tok,
        question,
        masked_inputs,
        ref_ids,
        answer_tag="Answer:",
        prompt_formatter=llama_chat_formatter,
    )

    # 3) vLLM teacher-forced scorer (TinyLlama via vLLM)
    vllm_model = get_model_vllm("small")

    res_vllm = score_reference_autoregressive_vllm(
        vllm_model,
        question,
        masked_inputs,
        " The answer is 3.",
        answer_tag="Answer:",
        prompt_formatter=llama_chat_formatter,
    )

    # 4) vLLM generation sample
    out = vllm_model.infer([question])

    # -------------------------
    # Cleaner final output
    # -------------------------
    print("\n=== Device info ===")
    pprint(device_info())

    print("\n=== HF perplexity (TinyLlama via transformers) ===")
    pprint(res_hf)

    print("\n=== vLLM perplexity (TinyLlama via vLLM) ===")
    pprint(res_vllm)

    print("\n=== vLLM generation sample ===")
    print(out[0].text[:200])


if __name__ == "__main__":
    main()