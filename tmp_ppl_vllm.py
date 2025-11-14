# /projects/bfoj/AttrLLM/tmp_ppl_vllm.py
from loader.perplexity import score_reference_autoregressive_vllm
from loader import get_model_vllm, get_example_by_id
from loader import device_info, set_seed

def main():
    print("== Device ==")
    print(device_info())
    set_seed(123)

    m = get_model_vllm("small")

    ex = get_example_by_id("reasoning", "example_1")
    question = ex["prompt"]
    # for now, use 2 simple "contexts"
    masked_inputs = ["", "(mask removes context)"]
    reference_text = " The answer is 3."

    res = score_reference_autoregressive_vllm(
        m,
        question,
        masked_inputs,
        reference_text,
        answer_tag="Answer:",
    )
    print("vLLM teacher-forced block:", res)

if __name__ == "__main__":
    main()