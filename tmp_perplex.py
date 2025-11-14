from transformers import AutoTokenizer, AutoModelForCausalLM
from loader import score_reference_autoregressive_hf
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tok = AutoTokenizer.from_pretrained(model_name)
mdl = AutoModelForCausalLM.from_pretrained(model_name).to("cuda").eval()

# Ensure pad token
if tok.pad_token is None and tok.eos_token is not None:
    tok.pad_token = tok.eos_token
mdl.config.pad_token_id = tok.pad_token_id
tok.padding_side = "left"

question = "Count the number of r's in strawberry."
masked_inputs = ["", "(mask removes context)"]
reference = " The answer is 3."
ref_ids = tok.encode(reference, add_special_tokens=False)

res = score_reference_autoregressive_hf(
    mdl, tok, question, masked_inputs, ref_ids, answer_tag="Answer:"
)
print(res)
