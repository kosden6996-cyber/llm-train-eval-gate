"""Dataset: public-domain text, character vocabulary, fixed train / validation / test split.

The test split is used only by evaluate.py. Training and checkpoint selection
see train and validation only, so the release decision is made on data no
version has been tuned on.
"""
import hashlib
import json
import os
import urllib.request

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = os.path.join("data", "input.txt")


def load_text() -> str:
    if not os.path.exists(PATH):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL, PATH)
    with open(PATH, encoding="utf-8") as f:
        return f.read()


def manifest(text: str) -> dict:
    return {"source": URL, "chars": len(text), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


class Vocab:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)

    def __len__(self):
        return len(self.chars)


def splits(text: str, vocab: Vocab):
    """90% train, 5% validation, 5% test, contiguous so no line leaks across splits."""
    data = torch.tensor(vocab.encode(text), dtype=torch.long)
    n = len(data)
    a, b = int(n * 0.90), int(n * 0.95)
    return data[:a], data[a:b], data[b:]


def batch(data, block_size, batch_size, generator):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
