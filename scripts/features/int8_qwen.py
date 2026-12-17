"""Own int8 (W8A16) version of Qwen3-VL-Embedding-8B, whose bf16 weights (15.2 GiB) do not fit next to the desktop on the 16 GB card.

The 252 language-model linears are stored as int8 with one fp32 scale per group of input columns (symmetric absmax, round to
nearest); the vision encoder and norms stay bf16 on the GPU, and the token-embedding table stays in RAM (a row lookup, no layer
runs off the GPU). Activations stay bf16. Pilot (results/qwen8b_pilot/compare.md, NOTES): group 32 gives cosine 0.99872 to the
exact bf16 model, inside the bf16 batch noise in the tails, at 19.5 img/s and about 12.1 GiB card total under a 0.7 cap.
Used by extract_features.py --int8-group and qwen8b_pilot.py int8.
"""
import importlib.util
from pathlib import Path

import torch
from torch import nn

LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Int8Linear(nn.Module):
    """W8A16 linear: int8 weights, one fp32 scale per `group` input columns (0 = one per output row), symmetric absmax.

    absmax keeps the largest weight of each group exact and never clips; at 8 bits the rounding step is 1/254 of the group range,
    so clipping search or GPTQ buy little. Forward: dequantize in fp32, round once to the activation dtype, normal matmul.
    """

    def __init__(self, lin: nn.Linear, group: int, device: str) -> None:
        super().__init__()
        w = lin.weight.detach().to(device, torch.float32)
        o, i = w.shape
        g = group or i
        assert i % g == 0, f"in_features {i} not divisible by group {g}"
        wg = w.view(o, i // g, g)
        scale = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / 127.0
        self.register_buffer("q", torch.round(wg / scale).clamp_(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale)
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().to(device), requires_grad=False)
        self.shape = (o, i)
        self.rel_err = float(((self.q.float() * scale - wg).norm() / wg.norm()).item())  # relative weight error, for the log

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q.float().mul_(self.scale).view(self.shape).to(x.dtype)  # in place: one fp32 temp, not two
        return nn.functional.linear(x, w, self.bias)


class RamEmbedding(nn.Module):
    """Token-embedding table (1.16 GiB bf16) kept in RAM: only the looked-up rows go to the GPU. Held in a list so model.to() skips it."""

    def __init__(self, table: nn.Embedding) -> None:
        super().__init__()
        self.table = [table]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table[0](ids.cpu()).to(ids.device)


def load_embedder_cpu(path: str):
    """Bundled Qwen3VLEmbedder with the bf16 model left on the CPU (its __init__ would .to(cuda) all 15 GiB)."""
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", Path(path) / "scripts" / "qwen3_vl_embedding.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.Qwen3VLForEmbedding.to = lambda self, *a, **k: self
    emb = mod.Qwen3VLEmbedder(model_name_or_path=path, dtype=torch.bfloat16, attn_implementation="sdpa")
    del mod.Qwen3VLForEmbedding.to  # back to nn.Module.to
    return emb


def lm_linears(emb) -> dict[tuple[int, str], tuple[nn.Module, nn.Linear]]:
    """(layer, name) -> (parent module, bf16 linear) for the 7 projections of every decoder layer."""
    layers = emb.model.model.language_model.layers
    out = {(li, n): (blk, getattr(blk, n)) for li, layer in enumerate(layers)
           for blk in (layer.self_attn, layer.mlp) for n in LINEARS if hasattr(blk, n)}
    assert len(out) == 7 * len(layers), len(out)
    return out


def quantize(linears: dict[tuple[int, str], tuple[nn.Module, nn.Linear]], group: int, device: str) -> list[float]:
    """Swap every linear for an Int8Linear built from the bf16 master (kept in `linears`, so a variant can be requantized)."""
    errs = []
    for (_, name), (parent, lin) in linears.items():
        q = Int8Linear(lin, group, device)
        errs.append(q.rel_err)
        setattr(parent, name, q)
    torch.cuda.empty_cache()
    return errs


def place(emb, device: str) -> None:
    """Once, after the first quantize: embedding table to RAM, the rest (vision encoder, norms) to the GPU, Conv3d as a linear."""
    from extract_features import patch_embed_as_linear  # lazy: extract_features imports this module

    lm = emb.model.model.language_model
    lm.embed_tokens = RamEmbedding(lm.embed_tokens)
    emb.model.to(device)
    patch_embed_as_linear(emb.model.visual.patch_embed)


def build(path: str, group: int, device: str):
    """Ready-to-use int8 embedder and the per-layer relative weight errors."""
    emb = load_embedder_cpu(path)
    errs = quantize(lm_linears(emb), group, device)
    place(emb, device)
    return emb, errs
