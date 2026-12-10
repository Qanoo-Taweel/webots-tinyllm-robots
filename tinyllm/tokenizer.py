"""Tokenizers.

CharTokenizer: one token per character. Used for the model we ship, because it
is tiny, needs no extra library and is easy to port to JavaScript (website) or C
(microcontroller).

SPTokenizer: wraps the 512-token SentencePiece tokenizer of the original
stories260K checkpoint (tok512.model). Use it with `train.py --init` to
fine-tune Karpathy's pretrained stories260K weights instead of training from scratch.
"""
import json

PAD, BOS, EOS = 0, 1, 2


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i + 3 for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.chars) + 3

    @classmethod
    def from_texts(cls, texts):
        chars = sorted(set("".join(texts)) - {"\n"})
        return cls(chars)

    def encode(self, s):
        return [self.stoi.get(c, self.stoi.get(" ")) for c in s]

    def decode(self, ids):
        return "".join(self.itos.get(i, "") for i in ids)

    def to_json(self):
        return {"type": "char", "chars": "".join(self.chars)}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, ensure_ascii=False)


class SPTokenizer:
    def __init__(self, model_path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = self.sp.vocab_size()
        self.model_path = model_path

    def encode(self, s):
        return self.sp.encode(s)

    def decode(self, ids):
        return self.sp.decode([i for i in ids if i > 2])

    def to_json(self):
        return {"type": "sentencepiece", "model": self.model_path}


def load_tokenizer(meta):
    if meta["type"] == "char":
        return CharTokenizer(meta["chars"])
    return SPTokenizer(meta["model"])
