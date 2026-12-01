"""Import N0-TWAM's tactile expert into the flex-pi TactileExpert.

Isolated on purpose (licence): N0-TWAM weights are CC BY-NC-SA 4.0, so a
checkpoint initialised through this file is a derivative under that licence.
Delete this module and use `tactile_expert.init: action|random` to drop it.

Mapping (derived from the safetensors header of NeoteAI/n0-twam-base; the full
inventory is in docs/N0_TACTILE_EXPERT.md):

  N0 key                                         -> flex
  tactile_patch_embed.{weight[3072,192],bias}    -> model.tt_patch_embedding (Conv3d 48->3072, k=(1,2,2));
                                                    weight reshaped [3072,48,1,2,2] (N0 patchify order c,pf,ph,pw)
  sensor_id_embed.weight[4,3072]                 -> expert.sensor_embed (quadrant id = row-major 2x2 tile)
  tactile_norm.{weight,bias}[3072]               -> expert.in_norm
  mot.experts.tactile.in_proj   [1024,3072]      -> expert.in_proj
  mot.experts.tactile.time_proj [6144,3072]      -> expert.time_proj   (applied to the pre-SiLU time vector, as in N0)
  mot.experts.tactile.out_proj  [3072,1024]      -> expert.out_proj
  mot.experts.tactile.blocks.i.attn1.*           -> expert.blocks[i].self_attn.{q,k,v,o,norm_q,norm_k}
  mot.experts.tactile.blocks.i.ffn.net.{0.proj,2}-> expert.blocks[i].ffn.{0,2}
  mot.experts.tactile.blocks.i.scale_shift_table -> expert.blocks[i].modulation
  mot.experts.tactile.blocks.i.{attn2,norm2}.*   -> skipped (N0 runs no text cross-attn for tactile)
  tactile_proj_out.{weight[192,3072],bias}       -> model.tt_head.head
  scale_shift_table [1,2,3072] (output AdaLN)    -> model.tt_head.modulation
"""
from __future__ import annotations

import json
import os
import struct

import torch

N0_BLOCK_MAP = {
    "attn1.to_q.weight": "self_attn.q.weight", "attn1.to_q.bias": "self_attn.q.bias",
    "attn1.to_k.weight": "self_attn.k.weight", "attn1.to_k.bias": "self_attn.k.bias",
    "attn1.to_v.weight": "self_attn.v.weight", "attn1.to_v.bias": "self_attn.v.bias",
    "attn1.to_out.0.weight": "self_attn.o.weight", "attn1.to_out.0.bias": "self_attn.o.bias",
    "attn1.norm_q.weight": "self_attn.norm_q.weight", "attn1.norm_k.weight": "self_attn.norm_k.weight",
    "ffn.net.0.proj.weight": "ffn.0.weight", "ffn.net.0.proj.bias": "ffn.0.bias",
    "ffn.net.2.weight": "ffn.2.weight", "ffn.net.2.bias": "ffn.2.bias",
    "scale_shift_table": "modulation",
}
N0_BLOCK_SKIP_PREFIXES = ("attn2.", "norm2.")
N0_EXPERT_MAP = {
    "in_proj.weight": "in_proj.weight", "in_proj.bias": "in_proj.bias",
    "time_proj.weight": "time_proj.weight", "time_proj.bias": "time_proj.bias",
    "out_proj.weight": "out_proj.weight", "out_proj.bias": "out_proj.bias",
}
N0_TOP_TO_EXPERT = {
    "sensor_id_embed.weight": "sensor_embed.weight",
    "tactile_norm.weight": "in_norm.weight", "tactile_norm.bias": "in_norm.bias",
}


def safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def resolve_n0_path(n0_path: str) -> str:
    if os.path.isdir(n0_path):
        cand = os.path.join(n0_path, "transformer", "diffusion_pytorch_model.safetensors")
        if not os.path.isfile(cand):
            cand = os.path.join(n0_path, "diffusion_pytorch_model.safetensors")
        n0_path = cand
    if not os.path.isfile(n0_path):
        raise FileNotFoundError(f"N0 weights not found: {n0_path}")
    return n0_path


def _check_complete(path: str) -> None:
    h = safetensors_header(path)
    end = max(v["data_offsets"][1] for v in h.values())
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
    need = 8 + n + end
    have = os.path.getsize(path)
    if have < need:
        raise RuntimeError(f"{path} is incomplete ({have} of {need} bytes)")


def n0_tactile_state(n0_path: str) -> dict:
    """The N0 tensors this import consumes, keyed by their N0 names (fp32 on CPU)."""
    from safetensors import safe_open

    path = resolve_n0_path(n0_path)
    _check_complete(path)
    want = []
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            if k.startswith("mot.experts.tactile.") or k in (
                "tactile_patch_embed.weight", "tactile_patch_embed.bias",
                "tactile_proj_out.weight", "tactile_proj_out.bias", "scale_shift_table",
                *N0_TOP_TO_EXPERT,
            ):
                want.append(k)
        return {k: f.get_tensor(k).float() for k in want}


def build_expert_state(n0: dict, expert, num_layers: int) -> tuple[dict, list]:
    """Map N0 tensors onto TactileExpert state-dict names (shape-checked)."""
    target = expert.state_dict()
    out, skipped = {}, []
    for k, v in n0.items():
        if k in N0_TOP_TO_EXPERT:
            out[N0_TOP_TO_EXPERT[k]] = v
        elif k.startswith("mot.experts.tactile.blocks."):
            rest = k[len("mot.experts.tactile.blocks."):]
            i, sub = rest.split(".", 1)
            if sub.startswith(N0_BLOCK_SKIP_PREFIXES):
                skipped.append(k)
                continue
            if sub not in N0_BLOCK_MAP:
                raise KeyError(f"unmapped N0 block key {k}")
            out[f"blocks.{int(i)}.{N0_BLOCK_MAP[sub]}"] = v
        elif k.startswith("mot.experts.tactile."):
            sub = k[len("mot.experts.tactile."):]
            if sub not in N0_EXPERT_MAP:
                raise KeyError(f"unmapped N0 expert key {k}")
            out[N0_EXPERT_MAP[sub]] = v
    for k, v in out.items():
        if k not in target:
            raise KeyError(f"mapped key {k} not in TactileExpert")
        if k.endswith("modulation") and v.ndim == 3 and tuple(v.shape) != tuple(target[k].shape):
            raise ValueError(f"{k}: N0 {tuple(v.shape)} vs flex {tuple(target[k].shape)}")
        if tuple(v.shape) != tuple(target[k].shape):
            raise ValueError(f"{k}: N0 {tuple(v.shape)} vs flex {tuple(target[k].shape)}")
    missing = sorted(set(target) - set(out))
    if missing:
        raise KeyError(f"TactileExpert params not covered by N0 import: {missing[:8]}")
    n_blocks = len({k.split(".")[1] for k in out if k.startswith("blocks.")})
    if n_blocks != num_layers:
        raise ValueError(f"N0 tactile expert has {n_blocks} blocks, flex expects {num_layers}")
    return out, skipped


def import_n0_tactile(model, expert, n0_path: str) -> dict:
    if not n0_path:
        raise ValueError("tactile_expert.init=n0 needs tactile_expert.n0_path")
    n0 = n0_tactile_state(n0_path)
    state, skipped = build_expert_state(n0, expert, len(expert.blocks))
    expert.load_state_dict(state, strict=True)

    # Input patch embedding: Linear(192->3072) on (c,pf,ph,pw) patches == Conv3d
    # (48->3072, k=(1,2,2)) with the weight reshaped (verified in T3a).
    pe = model.tt_patch_embedding
    w = n0["tactile_patch_embed.weight"]
    if tuple(pe.weight.shape[:2]) != (w.shape[0], w.shape[1] // int(torch.tensor(pe.kernel_size).prod())):
        raise ValueError(f"tt_patch_embedding {tuple(pe.weight.shape)} vs N0 {tuple(w.shape)}")
    with torch.no_grad():
        pe.weight.copy_(w.reshape(pe.weight.shape).to(pe.weight.dtype))
        pe.bias.copy_(n0["tactile_patch_embed.bias"].to(pe.bias.dtype))
        head = model.tt_head
        if tuple(head.head.weight.shape) != tuple(n0["tactile_proj_out.weight"].shape):
            raise ValueError(f"tt_head.head {tuple(head.head.weight.shape)} vs N0 "
                             f"{tuple(n0['tactile_proj_out.weight'].shape)}")
        head.head.weight.copy_(n0["tactile_proj_out.weight"].to(head.head.weight.dtype))
        head.head.bias.copy_(n0["tactile_proj_out.bias"].to(head.head.bias.dtype))
        sst = n0["scale_shift_table"]
        if tuple(sst.shape) != tuple(head.modulation.shape):
            raise ValueError(f"tt_head.modulation {tuple(head.modulation.shape)} vs N0 scale_shift_table {tuple(sst.shape)}")
        head.modulation.copy_(sst.to(head.modulation.dtype))
    return {
        "n0_path": resolve_n0_path(n0_path),
        "imported_expert_tensors": len(state),
        "skipped_n0_tensors": len(skipped),
        "also_imported": ["tt_patch_embedding", "tt_head.head", "tt_head.modulation"],
    }
