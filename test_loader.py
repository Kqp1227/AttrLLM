print(">>> starting test_loader.py")

from loader import get_result_by_id, get_model

res = get_result_by_id("small", "reasoning", "ex1")
print("meta:", res["meta"])
print("shapley keys:", list(res["shapley"].keys()))
print("banzhaf keys:", list(res["banzhaf"].keys()))

m = get_model("small")
print("info:", m.info())
print("infer:", m.infer(["Hello world"])[0].text)

print(">>> success")

from loader import list_datasets, get_examples, get_example_by_id

print("datasets:", list_datasets())
print("reasoning[:2]:", get_examples("reasoning", n=2))
print("reasoning/ex1:", get_example_by_id("reasoning", "ex1"))

from loader import score_continuation
m = get_model("small")
sc = score_continuation(m, "The word is", "strawberry has three r letters")
print("mock perplexity:", sc["perplexity"], "len:", sc["target_len"])