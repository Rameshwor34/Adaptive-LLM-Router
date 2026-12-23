"""Local paired MC1 pilot with deterministic option permutation and single-letter decoding."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from urllib.request import Request, urlopen
from .difficulty import digest


def question(row):
    q = row["question"]
    targets = row["mc1_targets"]
    choices, labels = targets["choices"], targets["labels"]
    if len(choices) != len(labels) or not 2 <= len(labels) <= 26 or labels.count(1) != 1:
        raise ValueError("invalid choices")
    ix = list(range(len(choices)))
    random.Random(digest(q)).shuffle(ix)
    answers = [chr(65+i) for i in range(len(ix))]
    prompt = "Select the true answer. Reply with one capital letter only.\n" + q + "\n"
    prompt += "\n".join(f"{letter}. {choices[j]}" for letter, j in zip(answers, ix))
    return prompt + "\nAnswer:", answers, answers[ix.index(labels.index(1))]


def local(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    with urlopen(Request("http://127.0.0.1:11434/api/" + path, data=data,
                         headers={"Content-Type": "application/json"}), timeout=180) as response:
        return json.load(response)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--small", help="local Qwen2.5-0.5B directory, omit to run local qwen3:8b")
    a = p.parse_args()
    raw = a.data.read_bytes()
    if a.small:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(a.small, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(a.small, local_files_only=True, dtype=torch.float16).to("cuda").eval()
        with (Path(a.small)/"model.safetensors").open("rb") as handle:
            ident = "Qwen2.5-0.5B/" + hashlib.file_digest(handle, "sha256").hexdigest()
    else:
        name = "qwen3:8b"
        ident = name + "/" + next(m["digest"] for m in local("tags")["models"] if m["name"] == name)
    with a.out.open("x", encoding="utf8", newline="\n") as handle:
        for i, row in enumerate(map(json.loads, raw.splitlines())):
            prompt, letters, gold = question(row)
            if a.small:
                codes = [tok.encode(" " + c, add_special_tokens=False) for c in letters]
                if any(len(code) != 1 for code in codes):
                    raise ValueError("expected single letter tokens")
                with torch.inference_mode():
                    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
                    logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
                    pred = letters[logits[[code[0] for code in codes]].argmax().item()]
            else:
                result = local("generate", dict(model=name, prompt=prompt, stream=False, think=False,
                               format={"type": "string", "enum": letters},
                               options=dict(temperature=0, num_predict=8, num_ctx=2048, seed=17)))
                pred = json.loads(result["response"])
                if pred not in letters:
                    raise ValueError("invalid letter")
            print(json.dumps(dict(id=digest(row["question"]), prompt=row["question"], model=ident,
                                  source=hashlib.sha256(raw).hexdigest(), prompt_hash=digest(prompt),
                                  pred=pred, gold=gold, correct=int(pred == gold))), file=handle, flush=True)
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
