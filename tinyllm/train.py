"""Train the tiny LM on the synthetic command data.

  python -m tinyllm.train                      # from scratch, char tokenizer (what we ship)
  python -m tinyllm.train --init stories260K.pt --tokenizer tok512.model
                                               # fine-tune Karpathy's pretrained stories260K
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .data import make_dataset, fmt_example
from .model import ModelArgs, Transformer, load_llama2c_checkpoint
from .tokenizer import CharTokenizer, SPTokenizer, BOS, EOS, PAD


def encode_pair(tok, x, y):
    p = [BOS] + tok.encode(fmt_example(x))
    o = tok.encode(y) + [EOS]
    return p, o


def batches(pairs, tok, bs, gen):
    while True:
        idx = torch.randint(len(pairs), (bs,), generator=gen)
        seqs = [encode_pair(tok, *pairs[i]) for i in idx]
        T = max(len(p) + len(o) for p, o in seqs) - 1
        X = torch.full((bs, T), PAD, dtype=torch.long)
        Y = torch.full((bs, T), -100, dtype=torch.long)  # -100 = ignored by the loss
        for b, (p, o) in enumerate(seqs):
            s = p + o
            X[b, :len(s) - 1] = torch.tensor(s[:-1])
            tgt = torch.tensor(s[1:])
            tgt[:len(p) - 1] = -100  # learn only the answer, not the question
            Y[b, :len(s) - 1] = tgt
        yield X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--init", default=None, help="llama2.c checkpoint, e.g. stories260K.pt")
    ap.add_argument("--tokenizer", default=None, help="SentencePiece model for --init, e.g. tok512.model")
    ap.add_argument("--resume", default=None, help="continue training our own checkpoint, e.g. weights/tinyllm.pt")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--out", default="weights")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--mix", default="0.75,0.1,0.15,0", help="share of drone, coach, sumo, maze examples")
    ap.add_argument("--sumo-labels", default=None, help="JSON {state: action} learned from games (sumo_learn.py)")
    ap.add_argument("--maze-extra", default=None, help="JSONL of maze states from the LM's own runs (maze_dagger.py)")
    ap.add_argument("--what", default="", help="one line for train_log.json: what this run changed")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    if a.sumo_labels:
        from . import data
        data.SUMO_LABELS = json.load(open(a.sumo_labels))["labels"]
    if a.maze_extra:
        from . import maze
        maze.EXTRA = [(d["prompt"], d["answer"]) for d in map(json.loads, open(a.maze_extra))]
    pairs = make_dataset(a.n, seed=a.seed, mix=tuple(float(v) for v in a.mix.split(",")))
    if a.resume:  # same character vocabulary, so the old weights can keep learning
        ck = torch.load(a.resume, map_location="cpu")
        tok = CharTokenizer(json.load(open(os.path.join(os.path.dirname(a.resume), "tokenizer.json"), encoding="utf-8"))["chars"])
        model = Transformer(ModelArgs(**ck["model_args"]))
        model.load_state_dict(ck["model"])
    elif a.init:
        tok = SPTokenizer(a.tokenizer)
        model = load_llama2c_checkpoint(a.init)
    else:
        tok = CharTokenizer.from_texts([fmt_example(x, y) for x, y in pairs] + ["0123456789.,-;:= "])
        model = Transformer(ModelArgs(vocab_size=tok.vocab_size, max_seq_len=512))
    print(f"params: {model.n_params():,}  vocab: {tok.vocab_size}  examples: {len(pairs):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(a.seed)
    it = batches(pairs, tok, a.bs, gen)
    warm = a.warmup
    t0 = time.time()
    log = []
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        X, Y = next(it)
        loss = F.cross_entropy(model(X).flatten(0, 1), Y.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  lr {lr:.2e}  {time.time() - t0:.0f}s", flush=True)
            log.append({"step": step, "loss": round(loss.item(), 5)})

    torch.save({"model": model.state_dict(), "model_args": model.args.__dict__}, f"{a.out}/tinyllm.pt")
    with open(f"{a.out}/tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tok.to_json(), f, ensure_ascii=False)
    run = {"what": a.what, "params": model.n_params(), "steps": a.steps, "lr": a.lr, "batch": a.bs,
           "examples": len(pairs), "mix": a.mix, "sumo_labels": a.sumo_labels, "maze_extra": a.maze_extra, "resumed_from": a.resume,
           "seconds": round(time.time() - t0), "log": log}
    log_path = f"{a.out}/train_log.json"
    if a.resume and os.path.exists(log_path):  # keep the history of earlier runs
        history = json.load(open(log_path))
        history.setdefault("later_runs", []).append(run)
        run = history
    with open(log_path, "w") as f:
        json.dump(run, f)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
