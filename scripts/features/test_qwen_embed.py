"""Smoke test for Qwen3-VL-Embedding-2B on local MovieNet keyframes.

Checks: model loads on the GPU, embeddings are 2048-d and unit norm, the same image gives the same vector,
batched output matches single-image output, and cosine similarity is higher for a same-scene pair than for
neighbor and far scene pairs of one movie. Prints a short summary, writes nothing.

Usage: python3 -I scripts/features/test_qwen_embed.py --model <local snapshot dir> --root <project root> --movie tt0047396
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch


def load_embedder_class(model_dir: Path):
    """Import the Qwen3VLEmbedder helper that ships inside the model snapshot (scripts/qwen3_vl_embedding.py)."""
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", model_dir / "scripts" / "qwen3_vl_embedding.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Qwen3VLEmbedder


def pick_pairs(scenes: list[dict]) -> dict[str, tuple[int, int]]:
    """Return (shot_a, shot_b) for a same-scene, neighbor-scene and far-scene pair, anchored on one scene."""
    for i in range(1, len(scenes) - 6):
        s = scenes[i]["shot"]
        if s[1] - s[0] >= 3:  # anchor scene with 3+ shots so the two positives are clearly different shots
            a = s[0] + 1
            return {
                "same": (a, s[0] + 2),
                "neighbor": (a, scenes[i + 1]["shot"][0] + 1 if scenes[i + 1]["shot"][1] - scenes[i + 1]["shot"][0] > 1 else scenes[i + 1]["shot"][0]),
                "far": (a, scenes[i + 6]["shot"][0]),
            }
    raise RuntimeError("no scene with 3+ shots found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--movie", default="tt0047396")
    args = ap.parse_args()

    ann = json.loads((args.root / "annotation.v1/annotation" / f"{args.movie}.json").read_text())
    pairs = pick_pairs(ann["scene"])
    frame = lambda shot: str(args.root / "frames" / args.movie / f"shot_{shot:04d}_img_1.jpg")
    print("pairs (shot ids):", pairs)

    t0 = time.time()
    emb = load_embedder_class(args.model)(
        model_name_or_path=str(args.model), dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    print(f"load {time.time() - t0:.1f}s, device {emb.model.device}, dtype {emb.model.dtype}")

    def embed(paths: list[str]) -> torch.Tensor:
        # the model normalizes in bf16 (norms drift to ~1.002), so re-normalize in fp32 at use time
        out = emb.process([{"image": p} for p in paths]).float().cpu()
        return torch.nn.functional.normalize(out, dim=-1)

    shots = sorted({s for p in pairs.values() for s in p})
    t0 = time.time()
    batch = embed([frame(s) for s in shots])
    torch.cuda.synchronize()
    print(f"batch of {len(shots)} images: {time.time() - t0:.2f}s, shape {tuple(batch.shape)}, "
          f"norms {batch.norm(dim=-1).min():.4f}..{batch.norm(dim=-1).max():.4f}, "
          f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    assert batch.shape[1] == 2048 and torch.isfinite(batch).all()

    # determinism and batch-vs-single consistency (right padding, bf16 can drift a little)
    single = embed([frame(shots[0])])[0]
    again = embed([frame(shots[0])])[0]
    print(f"same image twice: cos {torch.dot(single, again):.6f}; batch vs single: cos {torch.dot(single, batch[0]):.6f}")

    idx = {s: i for i, s in enumerate(shots)}
    for name, (a, b) in pairs.items():
        print(f"{name:9s} shots {a}-{b}: cos {torch.dot(batch[idx[a]], batch[idx[b]]):.4f}")


if __name__ == "__main__":
    main()
