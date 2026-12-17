"""Smoke test for the zero-shot Qwen3-VL-2B-Instruct same-scene baseline.

Shows the model two keyframes of one movie, asks whether they come from the same scene, and scores each pair as
logit("Yes") - logit("No") at the first answer token, in both frame orders. Prints a short summary, writes nothing.

Usage: python3 -I scripts/features/test_qwen_instruct.py --model <local dir> --root <project root> --movie tt0047396
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

PROMPT = "Do these two movie frames come from the same scene? Answer Yes or No."


def pick_pairs(scenes: list[dict]) -> dict[str, tuple[int, int]]:
    """Same-scene, neighbor-scene and far-scene shot pairs anchored on one scene with 3+ shots."""
    for i in range(1, len(scenes) - 6):
        s = scenes[i]["shot"]
        if s[1] - s[0] >= 3:
            return {
                "same": (s[0] + 1, s[0] + 2),
                "neighbor": (s[0] + 1, scenes[i + 1]["shot"][0]),
                "far": (s[0] + 1, scenes[i + 6]["shot"][0]),
            }
    raise RuntimeError("no scene with 3+ shots found")


@torch.no_grad()
def yes_no_score(model, processor, imgs: list[Image.Image], yes_id: int, no_id: int) -> float:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], images=imgs, return_tensors="pt").to(model.device)
    logits = model(**inputs).logits[0, -1].float()  # next-token logits right after the assistant prompt
    return (logits[yes_id] - logits[no_id]).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--movie", default="tt0047396")
    args = ap.parse_args()

    ann = json.loads((args.root / "annotation.v1/annotation" / f"{args.movie}.json").read_text())
    pairs = pick_pairs(ann["scene"])
    load = lambda s: Image.open(args.root / "frames" / args.movie / f"shot_{s:04d}_img_1.jpg").convert("RGB")
    print("pairs (shot ids):", pairs)

    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    yes_id, no_id = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    print(f"load {time.time() - t0:.1f}s, yes/no token ids {yes_id}/{no_id}")

    for name, (a, b) in pairs.items():
        t0 = time.time()
        ab = yes_no_score(model, processor, [load(a), load(b)], yes_id, no_id)
        ba = yes_no_score(model, processor, [load(b), load(a)], yes_id, no_id)
        print(f"{name:9s} shots {a}-{b}: score ab {ab:+.2f} ba {ba:+.2f} mean {(ab + ba) / 2:+.2f} ({time.time() - t0:.1f}s)")
    print(f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
