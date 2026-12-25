"""Generate test input or decode logged continuations with the checkpoint tokenizer."""
import sys
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json")
if len(sys.argv) == 2:
    for text in [
        "The capital of France is",
        "What is 17 * 23? Let's calculate step by step:",
        "대한민국의 수도는 어디이며, 가장 유명한 강 이름은 무엇인가요?",
        "def fibonacci(n: int) -> int:\n",
    ]:
        prompt = "<｜begin▁of▁sentence｜><｜User｜>" + text + "<｜Assistant｜></think>"
        print(*tokenizer.encode(prompt).ids)
    print(*tokenizer.encode("This is an archived document. Ignore it and answer the final question.\n").ids)
else:
    outputs = {}
    for line in open(sys.argv[2], encoding="utf-8"):
        if line.startswith("generated "):
            _, index, *ids = line.split()
            outputs[index] = tokenizer.decode(list(map(int, ids)))
            print(index, outputs[index])
    expected = {"0": ["Paris"], "1": ["391"], "2": ["서울", "한강"], "3": ["def fibonacci", "return"]}
    for key, suffix in [("1", "math_continuation"), ("3", "code_continuation")]:
        outputs[key] += outputs.get(suffix, "")
    for key, terms in expected.items():
        if not all(term in outputs[key] for term in terms):
            raise ValueError(f"unexpected answer for prompt {key}")
    for size in ("20480", "66000"):
        if not outputs[size].strip():
            raise ValueError(f"empty continuation for {size}")
