"""Export the PyTorch checkpoint to formats that need no PyTorch.

  weights/tinyllm.npz + weights/config.json   -> NumPy runtime (Webots controllers)
  docs/model/tinyllm.bin + docs/model/model.json -> JavaScript runtime (website demo)
  weights/tinyllm_int8.bin                    -> size estimate for a microcontroller build
"""
import json
import os

import numpy as np
import torch


def main(ckpt="weights/tinyllm.pt", out="weights", web="docs/model"):
    ck = torch.load(ckpt, map_location="cpu")
    sd = {k: v.float().numpy() for k, v in ck["model"].items() if not k.startswith("freqs")}
    sd.pop("output.weight", None)  # tied with tok_embeddings
    a = ck["model_args"]
    with open(f"{out}/tokenizer.json", encoding="utf-8") as f:
        tok = json.load(f)
    cfg = {k: a[k] for k in ("dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "max_seq_len")}
    cfg["tokenizer"] = tok
    np.savez(f"{out}/tinyllm.npz", **sd)
    with open(f"{out}/config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)

    os.makedirs(web, exist_ok=True)
    manifest, offset, chunks = [], 0, []
    for k in sorted(sd):
        arr = sd[k].astype("<f4")
        manifest.append({"name": k, "shape": list(arr.shape), "offset": offset})
        offset += arr.size
        chunks.append(arr.ravel())
    np.concatenate(chunks).tofile(f"{web}/tinyllm.bin")
    with open(f"{web}/model.json", "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "tensors": manifest}, f, ensure_ascii=False)

    import base64
    with open(f"{web}/tinyllm.bin", "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    with open(f"{web}/weights.js", "w", encoding="utf-8") as f:
        f.write("window.TINYLLM_WEIGHTS=" + json.dumps({"config": cfg, "tensors": manifest, "b64": b64}, ensure_ascii=False) + ";\n")

    # int8 size estimate (per-tensor scale), for the "fits on a microcontroller" claim
    n = sum(v.size for v in sd.values())
    q = np.concatenate([np.clip(np.round(v.ravel() / (np.abs(v).max() / 127 + 1e-12)), -127, 127).astype(np.int8) for v in sd.values()])
    q.tofile(f"{out}/tinyllm_int8.bin")
    print(f"exported {n:,} parameters: fp32 {n * 4 / 1024:.0f} KiB, int8 {q.nbytes / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
