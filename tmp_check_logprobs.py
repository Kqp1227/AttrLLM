# tmp_check_logprobs.py
from loader import get_model_vllm
import math

def to_chosen_floats(raw):
    """
    Try to convert vLLM's per-step logprobs to a list[float] for the
    chosen tokens. Handles multiple vLLM formats.
    """
    if raw is None:
        return None
    if len(raw) == 0:
        return []

    # Case 1: already floats/ints
    if isinstance(raw[0], (float, int)):
        return [float(x) for x in raw]

    # Case 2: list of dicts with "logprob"
    #   e.g. [{'token': ' the', 'logprob': -1.2, ...}, ...]
    if isinstance(raw[0], dict) and "logprob" in raw[0]:
        return [float(x["logprob"]) for x in raw]

    # Case 3: list of dicts (top-k per step): {token_str: LogprobObj, ...}
    #   We don't know which is the chosen token, so take the max as a proxy.
    #   (At low temperature this often equals the chosen; it's a reasonable demo.)
    try:
        picked = []
        for step in raw:
            if isinstance(step, dict) and len(step) > 0:
                # values might be Logprob objects or dicts with .logprob
                vals = []
                for v in step.values():
                    try:
                        # v could have .logprob attr
                        vals.append(float(getattr(v, "logprob")))
                    except Exception:
                        # or be a dict with 'logprob' key
                        try:
                            vals.append(float(v["logprob"]))
                        except Exception:
                            pass
                if vals:
                    picked.append(max(vals))
        if picked:
            return picked
    except Exception:
        pass

    # Fallback: unknown structure
    return None

def main():
    m = get_model_vllm("small")
    outs = m.infer(["Why is the sky blue?"], max_tokens=20, temperature=0.1, logprobs=5)
    o = outs[0]

    lp_list = to_chosen_floats(o.logprobs)
    print("TEXT:", o.text)
    print("token_ids len:", len(o.token_ids) if o.token_ids else 0)
    print("logprobs len:", len(lp_list) if lp_list else 0)

    if lp_list:
        avg_lp = sum(lp_list) / len(lp_list)
        print("avg_lp:", avg_lp)
        print("ppl (free-run):", math.exp(-avg_lp))
    else:
        print("No per-token logprobs available (or unrecognized format).")

if __name__ == "__main__":
    main()