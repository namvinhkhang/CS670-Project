#!/usr/bin/env python3
"""Pilot for Qwen3-VL-Embedding-8B on the 16 GB card: exact bf16 reference, own int8 weight-only version, llama.cpp GGUF, compared.

The 8B bf16 weights (15.2 GiB) do not fit next to the desktop, so the int8 mode stores the 252 language-model linears in int8
(W8A16: symmetric, one fp32 scale per group of input columns, round to nearest) and keeps the vision encoder, token embeddings
and norms in bf16. Activations stay bf16; each linear dequantizes its weight in fp32, rounds once to bf16 and runs the normal
matmul, so the only difference from the real model is the weight rounding. All modes embed the same pilot frames (val pairs
only, never test) in the same order and batches, so their features compare row by row.

Modes (run with the movienet interpreter and -I, HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1):
  ref    exact bf16 8B, part of the weights offloaded to RAM (extract_features.py --gpu-gib path). Writes ref_b<bs>.npy;
         run it at two batch sizes, the difference between them is the bf16 noise floor.
  int8   quantize from the local bf16 weights, one variant per --group-sizes value (0 = one scale per output row), each
         written as int8_g<g>.npy with img/s and VRAM in int8_g<g>.json. The bf16 master copy stays in RAM between variants.
  gguf   client for a running llama-server (Q8_0 GGUF + mmproj, --embeddings --pooling last), writes gguf_<tag>.npy.
  compare  table of every saved variant against ref_b32.npy: frame cosine, pair-cosine agreement, pair AUC -> compare.md.
"""
import argparse
import base64
import csv
import io
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir

LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pilot_pairs(pairs_csv: str, n: int, seed: int) -> list[dict]:
    """n main val pairs, half same-scene and half different-scene, fixed seed."""
    with open(pairs_csv) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and r["main"] == "1"]
    rng = np.random.default_rng(seed)
    out = []
    for lab in ("1", "0"):
        sub = [r for r in rows if r["label"] == lab]
        out += [sub[i] for i in sorted(rng.choice(len(sub), n // 2, replace=False))]
    return out


def pilot_frames(pairs: list[dict]) -> list[str]:
    return sorted({r["path_a"] for r in pairs} | {r["path_b"] for r in pairs})


def load_images(frames_dir: str, paths: list[str]) -> list[Image.Image]:
    return [Image.open(Path(frames_dir) / p).convert("RGB") for p in paths]


def vram_total_gib() -> float:
    """Card-wide VRAM in use (desktop included), the number the user's limit is about."""
    out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True).stdout
    js = json.loads(next(line for line in out.splitlines() if line.startswith("{")))
    return int(js["card0"]["VRAM Total Used Memory (B)"]) / 2**30


def embed_all(encode, imgs: list[Image.Image], bs: int) -> tuple[np.ndarray, float]:
    """Embed in fixed batches; img/s is timed after the first batch (kernel warmup)."""
    feats, t0, n_timed = [], None, 0
    for i in range(0, len(imgs), bs):
        feats.append(encode(imgs[i:i + bs]))
        if t0 is None:
            t0 = time.time()
        else:
            n_timed += len(imgs[i:i + bs])
    return np.concatenate(feats), n_timed / (time.time() - t0) if n_timed else float("nan")


def make_int8_linear(torch):  # torch is imported lazily per mode, so the class is built here
    class _Int8Linear(torch.nn.Module):
        """W8A16 linear: int8 weights, one fp32 scale per `group` input columns (0 = per output row), symmetric absmax.

        absmax keeps the largest weight of each group exact and never clips; at 8 bits the rounding step is 1/254 of the group
        range, so clipping search or GPTQ buy little. Forward: dequantize in fp32, round once to the activation dtype, matmul.
        """

        def __init__(self, lin: torch.nn.Linear, group: int, device: str) -> None:
            super().__init__()
            w = lin.weight.detach().to(device, torch.float32)
            o, i = w.shape
            g = group or i
            assert i % g == 0, f"in_features {i} not divisible by group {g}"
            wg = w.view(o, i // g, g)
            scale = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / 127.0
            self.register_buffer("q", torch.round(wg / scale).clamp_(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale)
            self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.detach().to(device), requires_grad=False)
            self.shape = (o, i)
            # relative weight error of this layer, for the log
            self.rel_err = float(((self.q.float() * scale - wg).norm() / wg.norm()).item())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.q.float().mul_(self.scale).view(self.shape).to(x.dtype)  # in place: one fp32 temp, not two
            return torch.nn.functional.linear(x, w, self.bias)

    return _Int8Linear


def make_ram_embedding(torch):
    class _RamEmbedding(torch.nn.Module):
        """Token-embedding table (1.16 GiB bf16) kept in RAM: a row lookup, not compute, so only the looked-up rows go to the
        GPU and every layer still runs there. Held in a list so model.to(cuda) does not move it."""

        def __init__(self, table: torch.nn.Embedding) -> None:
            super().__init__()
            self.table = [table]

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.table[0](ids.cpu()).to(ids.device)

    return _RamEmbedding


def load_embedder_cpu(path: str):
    """Bundled Qwen3VLEmbedder with the bf16 model left on the CPU (its __init__ would .to(cuda) the whole 15 GiB)."""
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", Path(path) / "scripts" / "qwen3_vl_embedding.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.Qwen3VLForEmbedding.to = lambda self, *a, **k: self
    emb = mod.Qwen3VLEmbedder(model_name_or_path=path, dtype=torch.bfloat16, attn_implementation="sdpa")
    del mod.Qwen3VLForEmbedding.to  # back to nn.Module.to
    return emb


def run_ref(a: argparse.Namespace, imgs: list[Image.Image], out: Path) -> None:
    import torch

    from extract_features import build_encoder

    torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    _, encode, _ = build_encoder("qwen", a.model_path, "cuda", a.gpu_gib)
    feats, ips = embed_all(encode, imgs, a.batch_size)
    np.save(out / f"ref_b{a.batch_size}.npy", feats.astype(np.float32))
    info = {"mode": "ref", "batch_size": a.batch_size, "gpu_gib": a.gpu_gib, "img_per_s": round(ips, 2),
            "torch_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "torch_reserved_peak_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2), "vram_total_gib_end": round(vram_total_gib(), 2)}
    (out / f"ref_b{a.batch_size}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def run_int8(a: argparse.Namespace, imgs: list[Image.Image], out: Path) -> None:
    import torch

    from extract_features import patch_embed_as_linear

    torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    Int8 = make_int8_linear(torch)
    emb = load_embedder_cpu(a.model_path)
    layers = emb.model.model.language_model.layers
    master = {(li, name): getattr(blk, name) for li, layer in enumerate(layers)
              for blk in (layer.self_attn, layer.mlp) for name in LINEARS if hasattr(blk, name)}
    assert len(master) == 7 * len(layers), len(master)
    owner = {(li, n): (layers[li].self_attn if n in LINEARS[:4] else layers[li].mlp) for li, n in master}
    placed = False
    print(f"vram before load {vram_total_gib():.2f} GiB", flush=True)
    for g in a.group_sizes:
        errs = []
        for key, lin in master.items():  # requantize every variant from the bf16 master kept on the CPU
            q = Int8(lin, g, "cuda")
            errs.append(q.rel_err)
            setattr(owner[key], key[1], q)
        torch.cuda.empty_cache()
        if not placed:  # vision encoder and norms: bf16 on the GPU; the master linears are no longer in the tree
            lm = emb.model.model.language_model
            lm.embed_tokens = make_ram_embedding(torch)(lm.embed_tokens)
            emb.model.to("cuda")
            patch_embed_as_linear(emb.model.visual.patch_embed)
            placed = True
        torch.cuda.reset_peak_memory_stats()
        encode = lambda ims: emb.process([{"image": im} for im in ims], normalize=False).float().cpu().numpy()
        feats, ips = embed_all(encode, imgs, a.batch_size)
        np.save(out / f"int8_g{g}.npy", feats.astype(np.float32))
        info = {"mode": "int8", "group": g, "batch_size": a.batch_size, "img_per_s": round(ips, 2),
                "weight_rel_err_mean": round(float(np.mean(errs)), 5), "weight_rel_err_max": round(float(np.max(errs)), 5),
                "torch_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "torch_reserved_peak_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2), "vram_total_gib_end": round(vram_total_gib(), 2)}
        (out / f"int8_g{g}.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info), flush=True)


def gguf_prompt(model_path: str) -> tuple[str, str]:
    """Text before and after the image, rendered by the embedder's own chat template (system instruction, generation prompt).

    The vision block is cut out: llama.cpp's mtmd adds <|vision_start|>/<|vision_end|> around the image itself (verified 2026-12-04:
    --wrap-vision adds 2 tokens per frame and drops the cosine to bf16 from 0.99553 to 0.97886, so leave it off)."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(model_path)
    conv = [{"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
            {"role": "user", "content": [{"type": "image"}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    block = "<|vision_start|><|image_pad|><|vision_end|>"
    assert text.count(block) == 1, text
    return tuple(text.split(block))


def run_gguf(a: argparse.Namespace, paths: list[str], out: Path) -> None:
    pre, post = gguf_prompt(a.model_path)
    if a.wrap_vision:
        pre, post = pre + "<|vision_start|>", "<|vision_end|>" + post
    feats = []
    t0 = time.time()
    for i in range(0, len(paths), a.batch_size):
        inputs = []
        for p in paths[i:i + a.batch_size]:
            b64 = base64.b64encode((Path(a.frames) / p).read_bytes()).decode()
            inputs.append({"content": [{"type": "text", "text": pre},
                                       {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                       {"type": "text", "text": post}]})
        req = urllib.request.Request(f"{a.server}/v1/embeddings", data=json.dumps({"input": inputs, "encoding_format": "float"}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = sorted(json.load(r)["data"], key=lambda d: d["index"])
        feats += [d["embedding"] for d in data]
    feats = np.asarray(feats, dtype=np.float32)
    assert feats.shape[0] == len(paths), feats.shape
    tag = a.tag + ("_wrap" if a.wrap_vision else "")
    np.save(out / f"gguf_{tag}.npy", feats)
    info = {"mode": "gguf", "tag": tag, "img_per_s_incl_http": round(len(paths) / (time.time() - t0), 2), "dim": feats.shape[1]}
    (out / f"gguf_{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def run_compare(pairs: list[dict], paths: list[str], out: Path) -> None:
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from evaluate import md

    ref = unit(np.load(out / "ref_b32.npy"))
    idx = {p: i for i, p in enumerate(paths)}
    ia, ib = [idx[r["path_a"]] for r in pairs], [idx[r["path_b"]] for r in pairs]
    y = np.array([int(r["label"]) for r in pairs])
    pair_cos = lambda f: (f[ia] * f[ib]).sum(1)
    ref_pc = pair_cos(ref)
    rows = []
    for fp in sorted(out.glob("*.npy")):
        f = unit(np.load(fp))
        if f.shape != ref.shape:
            rows.append([fp.stem, f"shape {f.shape}"] + [""] * 6)
            continue
        cos = (f * ref).sum(1)
        pc = pair_cos(f)
        info = json.loads(fp.with_suffix(".json").read_text()) if fp.with_suffix(".json").exists() else {}
        speed = info.get("img_per_s", info.get("img_per_s_incl_http", ""))
        rows.append([fp.stem, f"{cos.mean():.5f}", f"{np.percentile(cos, 1):.5f}", f"{cos.min():.5f}",
                     f"{spearmanr(pc, ref_pc).statistic:.4f}", f"{np.abs(pc - ref_pc).max():.4f}", f"{roc_auc_score(y, pc):.4f}", speed])
    head = ["variant", "cos to ref mean", "cos p1", "cos min", "pair-cos Spearman", "pair-cos max abs diff", "pair AUC", "img/s"]
    table = pd.DataFrame(rows, columns=head).set_index("variant")
    text = (f"# Qwen3-VL-Embedding-8B pilot ({len(paths)} frames, {len(pairs)} val pairs)\n\n"
            "Reference: exact bf16 8B, batch 32 (`ref_b32`). `ref_b8` is the same model at batch 8: its row is the bf16 noise floor.\n\n"
            + md(table) + "\n")
    (out / "compare.md").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "int8", "gguf", "compare"])
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--model-path", default="/home/jerry/models/Qwen3-VL-Embedding-8B")
    ap.add_argument("--out-dir", default="results/qwen8b_pilot")
    ap.add_argument("--n-pairs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--vram-frac", type=float, default=0.5)
    ap.add_argument("--gpu-gib", type=float, default=6.0, help="ref: GiB of bf16 weights kept on the GPU, the rest in RAM")
    ap.add_argument("--group-sizes", type=int, nargs="+", default=[0, 128, 32], help="int8: 0 = per output row")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="gguf: llama-server address")
    ap.add_argument("--tag", default="q8_0", help="gguf: name of the output file")
    ap.add_argument("--wrap-vision", action="store_true", help="gguf: add <|vision_start|>/<|vision_end|> around the image ourselves")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = pilot_pairs(a.pairs, a.n_pairs, a.seed)
    paths = pilot_frames(pairs)
    (out / "frames.txt").write_text("\n".join(paths) + "\n")
    print(f"{len(pairs)} val pairs, {len(paths)} frames", flush=True)
    if a.mode == "compare":
        run_compare(pairs, paths, out)
    elif a.mode == "gguf":
        run_gguf(a, paths, out)
    else:
        imgs = load_images(a.frames, paths)
        (run_ref if a.mode == "ref" else run_int8)(a, imgs, out)


if __name__ == "__main__":
    main()
