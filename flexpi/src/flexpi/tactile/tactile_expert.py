"""Third MoT expert for the 4DTac pseudo-tactile stream (flag `tactile_expert`).

Without it, 4DTac's tactile tokens ride inside the VIDEO expert (like the
pointmap stream). With it, the same tokens -- same positions in the joint
sequence, same mask, same RoPE -- are processed by their own 1024-wide expert,
which can be initialised from N0-TWAM's tactile expert (`n0_import.py`).

Joint sequence order is unchanged: MoT concatenates experts in insertion order
(video, tactile, action) and the video expert carries [V | D | P], so the
sequence is still [V | D | P | T | A] and every mask builder keeps working.

Expert interface (N0-style narrow expert, see docs/N0_TACTILE_EXPERT.md):
    tokens [B, St, 3072] (tt_patch_embedding output)
      + sensor_embed[quadrant] -> in_norm (LN, affine) -> in_proj -> [B, St, 1024]
    t      [B, St, 3072] (video_expert.time_embedding output, pre-SiLU)
      -> time_proj -> t_mod [B, St, 6, 1024]
    blocks: DiTBlock without text cross-attention (N0 runs none for tactile)
    out:   out_proj -> [B, St, 3072] -> tt_head (unchanged)
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from flexpi.models.wan_video_dit import DiTBlock


class TactileDiTBlock(DiTBlock):
    """DiTBlock with no text cross-attention.

    MoT only touches `cross_attn` / `norm3` when the expert's context payload is
    not None, and the tactile expert's payload is always None. Dropping the
    modules keeps every parameter on the gradient path (no unused params under
    ZeRO) and matches N0, whose tactile expert skips attn2.
    """

    def __init__(self, hidden_dim: int, attn_head_dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__(hidden_dim, attn_head_dim, num_heads, ffn_dim, eps)
        del self.cross_attn
        del self.norm3

    def forward(self, *args, **kwargs):  # never called: MoT drives blocks via pre/post halves
        raise NotImplementedError("TactileDiTBlock is only driven through MoT.")


class TactileExpert(nn.Module):
    def __init__(
        self,
        shared_dim: int = 3072,
        hidden_dim: int = 1024,
        ffn_dim: int = 4096,
        num_heads: int = 24,
        attn_head_dim: int = 128,
        num_layers: int = 30,
        num_sensors: int = 4,
        eps: float = 1e-6,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if num_heads * attn_head_dim != shared_dim:
            raise ValueError(
                f"shared_dim={shared_dim} must equal num_heads*attn_head_dim="
                f"{num_heads * attn_head_dim} (the joint attention width)"
            )
        self.shared_dim = int(shared_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.num_sensors = int(num_sensors)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.sensor_embed = nn.Embedding(self.num_sensors, self.shared_dim)
        self.in_norm = nn.LayerNorm(self.shared_dim, eps=eps, elementwise_affine=True)
        self.in_proj = nn.Linear(self.shared_dim, self.hidden_dim)
        self.time_proj = nn.Linear(self.shared_dim, 6 * self.hidden_dim)
        self.blocks = nn.ModuleList([
            TactileDiTBlock(self.hidden_dim, self.attn_head_dim, self.num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.out_proj = nn.Linear(self.hidden_dim, self.shared_dim)
        nn.init.zeros_(self.sensor_embed.weight)

    # The 256x256 gel canvas is a 2x2 grid of 128x128 tiles (row-major), so on
    # the patch grid each quadrant is one tile. Sensor id = quadrant index.
    @staticmethod
    def quadrant_ids(grid_size, device) -> torch.Tensor:
        f, h, w = (int(x) for x in grid_size)
        if h % 2 or w % 2:
            raise ValueError(f"tactile patch grid {h}x{w} is not divisible into 2x2 tiles")
        rows = (torch.arange(h, device=device) >= h // 2).long()
        cols = (torch.arange(w, device=device) >= w // 2).long()
        q = (rows[:, None] * 2 + cols[None, :]).reshape(-1)       # [h*w]
        return q.repeat(f)                                        # frame-major token order

    def embed_in(self, tokens: torch.Tensor, grid_size) -> torch.Tensor:
        ids = self.quadrant_ids(grid_size, tokens.device)
        if ids.numel() != tokens.shape[1]:
            raise ValueError(f"sensor ids {ids.numel()} != tactile tokens {tokens.shape[1]}")
        x = tokens + self.sensor_embed(ids).to(tokens.dtype)[None]
        # [tactile-expert] fp32 LayerNorm with fp32 affine params: under bf16 training the
        # module's weights are bf16, and F.layer_norm rejects a float input with bf16 weights.
        n = self.in_norm
        x = F.layer_norm(x.float(), n.normalized_shape, n.weight.float(), n.bias.float(), n.eps).to(tokens.dtype)
        return self.in_proj(x)

    def modulation(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B, St, shared_dim] time vector (pre-SiLU) -> [B, St, 6, hidden_dim]."""
        return self.time_proj(t).unflatten(-1, (6, self.hidden_dim))

    def embed_out(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(x)


def attach_tactile_expert(model, init: str = "n0", n0_path: Optional[str] = None, **expert_kwargs) -> dict:
    """Insert a TactileExpert into `model.mot` as the middle expert and initialise it.

    `init`: "n0" (import N0-TWAM tactile expert + its input/output chain),
            "action" (copy the action expert's blocks; README option b),
            "random".
    Returns a small report dict (also logged by the caller).
    """
    from flexpi.models.mot import MoT

    mot: MoT = model.mot
    if "tactile" in mot.mixtures:
        raise RuntimeError("tactile expert already attached")
    if getattr(model, "tactile_encoder", None) is None:
        raise ValueError("tactile_expert requires enable_tactile (no tactile stream to route)")

    ve = model.video_expert
    kw = dict(
        shared_dim=ve.hidden_dim, num_heads=mot.num_heads, attn_head_dim=mot.attn_head_dim,
        num_layers=mot.num_layers,
    )
    kw.update(expert_kwargs)
    expert = TactileExpert(**kw)
    expert.time_proj.weight.data.normal_(0.0, 0.02)
    expert.time_proj.bias.data.zero_()

    report = {"init": init}
    if init == "n0":
        from .n0_import import import_n0_tactile
        report.update(import_n0_tactile(model, expert, n0_path))
    elif init == "action":
        ae = model.action_expert
        if ae.hidden_dim != expert.hidden_dim:
            raise ValueError("action expert width differs from tactile expert width")
        for tb, ab in zip(expert.blocks, ae.blocks):
            sd = {k: v for k, v in ab.state_dict().items()
                  if not k.startswith(("cross_attn.", "norm3."))}
            tb.load_state_dict(sd, strict=True)
        report["copied_blocks"] = len(expert.blocks)
    elif init != "random":
        raise ValueError(f"unknown tactile_expert init {init!r}")

    expert.to(device=model.device, dtype=model.torch_dtype)
    # Rebuild the ModuleDict so iteration order is video, tactile, action.
    old = dict(mot.mixtures.items())
    order = ["video", "tactile", "action"] + [k for k in old if k not in ("video", "action")]
    new = nn.ModuleDict()
    for name in order:
        new[name] = expert if name == "tactile" else old[name]
    mot.mixtures = new
    mot.expert_order = list(new.keys())
    report["expert_order"] = mot.expert_order
    report["expert_params_M"] = round(sum(p.numel() for p in expert.parameters()) / 1e6, 1)
    return report
