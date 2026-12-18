"""Pure-NumPy inference for the tiny LM (no PyTorch needed at run time).

This is what the Webots controllers import. It reads weights/tinyllm.npz,
which `python -m tinyllm.export` writes from the trained PyTorch checkpoint.

    from tinyllm.runtime import CommandParser
    p = CommandParser()
    p.drone("fly a 2 meter square at 1.5 meters then land")
    # -> {'dsl': 'takeoff 1.5;square 2;land', 'actions': [...], 'source': 'llm', 'ms': 9.1}
"""
import json
import os
import time

import numpy as np

from .dsl import REJECT, LimitError, PlanError, parse_dsl, regex_baseline
from .tokenizer import BOS, EOS, load_tokenizer
from .data import SUMO_ACTIONS, STYLES, sumo_state_str, sumo_teacher
from .maze import maze_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "weights")


def _rmsnorm(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean() + eps) * w


def _silu(x):
    return x / (1.0 + np.exp(-x))


class TinyLM:
    def __init__(self, weights_dir=DEFAULT_WEIGHTS):
        z = np.load(os.path.join(weights_dir, "tinyllm.npz"))
        with open(os.path.join(weights_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.cfg = cfg
        self.tok = load_tokenizer(cfg["tokenizer"])
        self.dim, self.L = cfg["dim"], cfg["n_layers"]
        self.H, self.KV = cfg["n_heads"], cfg["n_kv_heads"]
        self.hd = self.dim // self.H
        self.W = {k: z[k].astype(np.float32) for k in z.files}
        self.n_params = int(sum(v.size for k, v in self.W.items() if k != "output.weight"))
        inv = 1.0 / (10000.0 ** (np.arange(0, self.hd, 2) / self.hd))
        f = np.outer(np.arange(cfg["max_seq_len"]), inv)
        self.cos, self.sin = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)

    def _rope(self, x, pos):  # x: (heads, hd)
        xr, xi = x[:, 0::2], x[:, 1::2]
        c, s = self.cos[pos], self.sin[pos]
        out = np.empty_like(x)
        out[:, 0::2] = xr * c - xi * s
        out[:, 1::2] = xr * s + xi * c
        return out

    def step(self, token, pos, cache):
        W = self.W
        x = W["tok_embeddings.weight"][token]
        rep = self.H // self.KV
        for l in range(self.L):
            p = f"layers.{l}."
            h = _rmsnorm(x, W[p + "attention_norm.weight"])
            q = (W[p + "attention.wq.weight"] @ h).reshape(self.H, self.hd)
            k = (W[p + "attention.wk.weight"] @ h).reshape(self.KV, self.hd)
            v = (W[p + "attention.wv.weight"] @ h).reshape(self.KV, self.hd)
            q, k = self._rope(q, pos), self._rope(k, pos)
            cache[l][0].append(k)
            cache[l][1].append(v)
            K = np.stack(cache[l][0])  # (T, KV, hd)
            V = np.stack(cache[l][1])
            K = np.repeat(K, rep, axis=1)
            V = np.repeat(V, rep, axis=1)
            att = np.einsum("hd,thd->ht", q, K) / np.sqrt(self.hd)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            o = np.einsum("ht,thd->hd", att, V).reshape(-1)
            x = x + W[p + "attention.wo.weight"] @ o
            h = _rmsnorm(x, W[p + "ffn_norm.weight"])
            x = x + W[p + "feed_forward.w2.weight"] @ (_silu(W[p + "feed_forward.w1.weight"] @ h) * (W[p + "feed_forward.w3.weight"] @ h))
        x = _rmsnorm(x, W["norm.weight"])
        return W["tok_embeddings.weight"] @ x  # tied output layer

    def complete(self, prompt, max_new=120):
        """Greedy decoding until the end-of-answer token."""
        ids = [BOS] + self.tok.encode(prompt)
        cache = [([], []) for _ in range(self.L)]
        logits = None
        for pos, t in enumerate(ids):
            logits = self.step(t, pos, cache)
        out = []
        pos = len(ids)
        for _ in range(max_new):
            nxt = int(np.argmax(logits))
            if nxt == EOS or pos >= self.cfg["max_seq_len"] - 1:
                break
            out.append(nxt)
            logits = self.step(nxt, pos, cache)
            pos += 1
        return self.tok.decode(out)


    def next_token_probs(self, prompt):
        """Probabilities of the first answer character (used to sample a maze direction)."""
        ids = [BOS] + self.tok.encode(prompt)
        cache = [([], []) for _ in range(self.L)]
        for pos, t in enumerate(ids):
            logits = self.step(t, pos, cache)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return {self.tok.decode([i]): float(p[i]) for i in range(len(p)) if self.tok.decode([i])}


class CommandParser:
    """Sentence -> validated plan, with a safe fallback chain: LM -> regex rules -> hover."""

    def __init__(self, weights_dir=DEFAULT_WEIGHTS):
        self.lm = TinyLM(weights_dir)

    @staticmethod
    def _clean(text):
        text = text.lower().replace(">", " ").replace("'", "").replace("\u2019", "")  # don't -> dont
        return " ".join(text.split())

    def drone(self, text):
        t0 = time.perf_counter()
        raw = self.lm.complete(f"d:{self._clean(text)}>")
        ms = (time.perf_counter() - t0) * 1000
        try:
            actions = parse_dsl(raw)
            if raw.strip() == REJECT:
                return {"dsl": raw, "actions": [], "refused": True, "source": "llm: refused (cannot or must not do this)",
                        "ms": round(ms, 1)}
            return {"dsl": raw, "actions": actions, "source": "llm", "ms": round(ms, 1)}
        except LimitError as e:  # well formed but unsafe: refuse, never "fix" it with the regex rules
            return {"dsl": raw, "actions": [], "refused": True, "source": f"refused by the validator ({e})", "ms": round(ms, 1)}
        except PlanError as e:
            fb = regex_baseline(text)
            try:
                return {"dsl": fb, "actions": parse_dsl(fb), "source": f"regex fallback ({e})", "ms": round(ms, 1)}
            except (PlanError, TypeError, AttributeError):
                return {"dsl": "hover 3;land", "actions": parse_dsl("hover 3;land"),
                        "source": "safe default (could not understand)", "ms": round(ms, 1)}

    def coach(self, text):
        raw = self.lm.complete(f"c:{self._clean(text)}>", max_new=12).strip()
        return raw if raw in STYLES else "balanced"

    def maze(self, obs):
        """obs: tinyllm.maze.observation(...) -> one of north/east/south/west (or the raw text if odd;
        the caller's safety check refuses anything that is not an open direction)."""
        t0 = time.perf_counter()
        raw = self.lm.complete(f"m:{maze_prompt(obs)}>", max_new=8).strip()
        return raw, round((time.perf_counter() - t0) * 1000, 1)

    def maze_probs(self, obs):
        """The LM's probability for each direction (from the first letter of its answer: n, e, s, w)."""
        p = self.lm.next_token_probs(f"m:{maze_prompt(obs)}>")
        probs = {d: p.get(d[0], 0.0) for d in ("north", "east", "south", "west")}
        total = sum(probs.values()) or 1.0
        return {d: v / total for d, v in probs.items()}

    def sumo(self, state):
        """state: dict with keys sty, opp, dist, me, edge, t (see tinyllm.data.SUMO_FIELDS)."""
        raw = self.lm.complete(f"s:{sumo_state_str(state)}>", max_new=16).strip()
        return raw if raw in SUMO_ACTIONS else sumo_teacher(state)  # rules if the LM says something odd
