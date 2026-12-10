"""Optional Turkish -> English step with Helsinki-NLP OPUS-MT (MarianMT).

Our tiny LM already reads Turkish directly. This module is the alternative
pipeline from the course list: translate first, then parse the English.

  pip install transformers sentencepiece torch
  python -m tinyllm.translate "2 metre kare çiz sonra in"
"""
import sys

_MODEL = "Helsinki-NLP/opus-mt-tr-en"
_cache = {}


def tr_to_en(text):
    from transformers import MarianMTModel, MarianTokenizer  # heavy, so imported only when used
    if "m" not in _cache:
        _cache["t"] = MarianTokenizer.from_pretrained(_MODEL)
        _cache["m"] = MarianMTModel.from_pretrained(_MODEL)
    batch = _cache["t"]([text], return_tensors="pt", padding=True)
    out = _cache["m"].generate(**batch, max_new_tokens=64)
    return _cache["t"].decode(out[0], skip_special_tokens=True)


if __name__ == "__main__":
    en = tr_to_en(" ".join(sys.argv[1:]))
    print("English:", en)
    from .runtime import CommandParser
    print("Plan   :", CommandParser().drone(en)["dsl"])
