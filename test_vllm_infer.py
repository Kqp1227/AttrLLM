# /projects/bfoj/AttrLLM/test_vllm_infer.py
from loader import get_model_vllm
from pprint import pprint

def main():
    print("=== Loading vLLM model ===")
    m = get_model_vllm("small")
    pprint(m.info())

    print("\n=== Running inference ===")
    out = m.infer(
        ["Who is Stephen Curry?"],
        max_tokens=32,
        temperature=0.0,   # deterministic to make debugging easier
    )[0]

    print("\n=== Generated text (repr) ===")
    print(repr(out.text))          # show invisible whitespace

    print("\n=== First 300 chars ===")
    print(out.text[:300])

    print("\n=== Token IDs ===")
    print(out.token_ids)

    print("\n=== Token count ===")
    print(len(out.token_ids))

if __name__ == "__main__":
    main()