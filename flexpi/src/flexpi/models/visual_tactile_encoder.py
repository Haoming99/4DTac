"""4DTac stage-1 renderer: multi-view RGB -> pseudo-tactile canvas.

This is the *student* of the 4DTac method. The teacher is an offline geometric
oracle (``scripts/tactile/build_gt_gel_geometry.py`` ->
``scripts/tactile/build_pseudo_tactile.py``) which builds the supervision canvas
from simulator meshes and per-frame object poses. That oracle is privileged and can
only ever run at training time; this module learns to produce the same canvas from
inputs a real robot has -- camera images and forward kinematics.

Why this is not the previous renderer with a different input
------------------------------------------------------------
``tactile_encoder.TactileEncoder`` consumes cached MoGe geometry re-sampled onto a
nominal gel grid. Measured over 8 tasks, that geometry correlates with the true
gel-frame geometry at |corr| 0.029 -- indistinguishable from zero. The cause is
geometric rather than algorithmic: from the head camera the pad subtends ~6.4 px at
roughly 1 m, and at contact it is occluded by the grasped object. No amount of
re-deriving that pipeline recovers a 6 mm relief from it, so this module does not
try. It never unprojects depth onto the pad.

What it does instead
--------------------
The measured structure of the target decomposes into two factors that are
task-complementary -- a per-episode code (which object, how it was grasped) and a
causal temporal signal (how far the gripper has closed, and when):

  * on lift_can / lift_bottle a causal proprioception regression cuts error by
    ~50% while a per-episode code does nothing;
  * on insert_HDMI / grasp_classify it is exactly the reverse.

So the canvas is produced as ``basis @ code``, where the code is a function of both
factors. A linear probe on mean-pooled frozen DINOv3 features over deploy-available
RGB reaches skill 0.737 against the per-task-mean baseline, which is what licenses
the visual branch; gel pose alone barely clears that baseline at all.

Design notes that are load-bearing
----------------------------------
* **Decode at 32x32, refine to 128x128.** A 24-component basis reconstructs
  held-out canvases to L1 0.011-0.030, because the target is built by smooth
  generative processes (an inverse-Laplacian solve for shear, an area-averaged
  rasterisation for contact). It has almost no high-frequency content, so a
  pixel-space U-Net would add capacity exactly where there is nothing to fit.
* **The visual branch is bottlenecked deliberately.** 8 attention-pooled queries
  rather than a wide projection over 49 tokens: with 720 training episodes the
  failure mode is memorising episodes, and experiments show adding a
  third view *hurts*.
* **No recurrence.** Deploy calls this with ``T=1``
  (``flexpi.py`` -> ``_encode_tactile_raw(..., first_frame_only=True)``), so any
  hidden temporal state would have to live in the server anyway. Temporal context
  enters as explicit causal features in ``cond`` and as visual anchor differences,
  both of which degrade to exactly zero at ``T=1`` -- the same graceful degradation
  ``GelResponseHead`` already uses for ``geom_prev``.

Output matches ``TactileEncoder`` byte for byte -- ``[B, 3, F, 256, 256]`` in
[-1, 1] on the ``tactile_gel_256x256`` layout -- so stage 2 swaps one class and
nothing else moves.
"""
from __future__ import annotations

import logging
from typing import Sequence, Dict, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..composite_layouts import LayoutSpec, get_layout
from ..per_cam_compose import compose_from_per_cam
from .tactile_encoder import TACTILE_CANVAS_CHANNELS

logger = logging.getLogger(__name__)

N_CAUSAL = 12               # derived causal terms appended to the 14-D gel pose
COND_DIM = 14 + N_CAUSAL


def causal_features(pose: np.ndarray) -> np.ndarray:
    """[n, 14] episode gel poses -> [n, N_CAUSAL], every term causal.

    This lives in the model package rather than in the stage-1 script because three
    places must agree exactly on it -- stage-1 training, the stage-2 dataset, and
    the deploy server. A silent disagreement in feature order or scaling would load
    cleanly through ``strict=True`` and render a wrong canvas, which is precisely
    the failure mode the checkpoint's ``cond_layout`` guard exists to catch.

    Everything is a function of the episode PREFIX ``[0..t]``, so a controller can
    compute the identical vector online from its own rollout history.
    """
    sep = np.linalg.norm(pose[:, 0:3] - pose[:, 7:10], axis=1)
    dsep = np.diff(sep, prepend=sep[:1])
    sep_min = np.minimum.accumulate(sep)
    sep_max = np.maximum.accumulate(sep)
    ema = []
    for tau in (2.0, 8.0, 32.0):
        a = 1.0 / tau
        e = np.empty_like(sep)
        acc = sep[0]
        for i, v in enumerate(sep):
            acc += a * (v - acc)
            e[i] = acc
        ema.append(e)
    d_ema2 = np.diff(ema[0], prepend=ema[0][:1])
    t_norm = np.clip(np.arange(len(sep)) / 100.0, 0.0, 2.0)
    since_min = np.arange(len(sep)) - np.maximum.accumulate(
        np.where(sep <= sep_min + 1e-12, np.arange(len(sep)), 0))
    mid = (pose[:, 0:3] + pose[:, 7:10]) * 0.5
    dmid = np.linalg.norm(np.diff(mid, axis=0, prepend=mid[:1]), axis=1)
    return np.stack([sep * 10, dsep * 100, sep_min * 10, (sep - sep_min) * 100,
                     sep_max * 10, ema[0] * 10, ema[1] * 10, ema[2] * 10,
                     d_ema2 * 100, t_norm, since_min / 50.0,
                     dmid * 100], axis=1).astype(np.float32)


def collapse_gel_axis(vis: np.ndarray) -> np.ndarray:
    """[T, gel, view, P, C] -> [T, view, gel*P, C]; pass [T, view, P, C] through.

    The MoGe cache carries one geometry grid per gel, because its points are
    expressed in each pad's own frame. An appearance cache has no gel axis. Folding
    the gel axis into the token axis lets one renderer consume either.
    """
    if vis.ndim == 5:
        return vis.transpose(0, 2, 1, 3, 4).reshape(
            vis.shape[0], vis.shape[2], -1, vis.shape[4])
    return vis


DECODE_HW = 32          # basis is decoded here, then refined to the tile
CANVAS_HW = 128         # per-gel tile, matching the layout's slot size


class ViewEncoder(nn.Module):
    """[N, V, P, D_in] -> [N, V, P, width], with a per-view bias and patch positions."""

    def __init__(self, in_dim: int, width: int, views: int, tokens: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, width)
        self.view_embed = nn.Embedding(views, width)
        self.pos_embed = nn.Parameter(torch.zeros(tokens, width))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.view_embed.weight)

    def forward(self, vis: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.norm(vis))                       # [N,V,P,w]
        return x + self.pos_embed + self.view_embed.weight[None, :, None, :]


class AttnPool(nn.Module):
    """[N*V, P, w] -> [N*V, Q, w]. A learned query set reading the patch grid.

    Pooling to a handful of queries rather than flattening 49 tokens is the main
    regulariser in this module: it caps how much episode-specific detail the visual
    path can carry into the code.
    """

    def __init__(self, width: int, queries: int, heads: int = 4):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(queries, width))
        nn.init.trunc_normal_(self.q, std=0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_kv = nn.LayerNorm(width)
        self.norm_out = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(),
                                 nn.Linear(2 * width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kv = self.norm_kv(x)
        q = self.q[None].expand(x.shape[0], -1, -1)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return out + self.mlp(self.norm_out(out))


class Refiner(nn.Module):
    """[N, C_in, 32, 32] -> [N, 3, 128, 128], FiLM-conditioned on the state code."""

    def __init__(self, in_ch: int, width: int, cond_dim: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, width, 3, padding=1)
        self.g1 = nn.GroupNorm(8, width)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)
        self.film1 = nn.Linear(cond_dim, 2 * width)
        self.c3 = nn.Conv2d(width, width // 2, 3, padding=1)
        self.g3 = nn.GroupNorm(8, width // 2)
        self.film2 = nn.Linear(cond_dim, width // 2)
        self.c4 = nn.Conv2d(width // 2, width // 4, 3, padding=1)
        self.out = nn.Conv2d(width // 4, TACTILE_CANVAS_CHANNELS, 3, padding=1)
        # Zero-init both FiLM projections so the refiner starts as a plain conv
        # stack and the conditioning has to earn its effect.
        for m in (self.film1, self.film2):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)))
        h = self.c2(h)
        g, b = self.film1(z).chunk(2, dim=1)
        h = F.silu(h * (1.0 + g[:, :, None, None]) + b[:, :, None, None])
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = F.silu(self.g3(self.c3(h)))
        h = h * (1.0 + self.film2(z)[:, :, None, None])
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = F.silu(self.c4(h))
        return self.out(h)


class VisualTactileRenderer(nn.Module):
    """RGB + FK -> pseudo-tactile canvas, on the ``TactileEncoder`` contract."""

    def __init__(
        self,
        layout: str = "tactile_gel_256x256",
        cond_dim: int = 14,
        num_gels: int = 4,
        vis_views: int = 2,
        vis_tokens: int = 49,
        vis_dim: int = 768,
        vis_width: int = 128,
        vis_queries: int = 8,
        code_dim: int = 64,
        state_dim: int = 512,
        refine_width: int = 64,
        vis_dropout: float = 0.15,
        cond_dropout: float = 0.15,
        torch_dtype: torch.dtype = torch.float32,
        cond_keep: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self._layout_name = layout
        self._torch_dtype = torch_dtype
        self.cond_dim = cond_dim
        self.vis_views = vis_views
        self.vis_tokens = vis_tokens
        self.vis_dim = vis_dim
        self.code_dim = code_dim
        self.vis_dropout = vis_dropout
        self.cond_dropout = cond_dropout
        # Stage 2 reads this to decide whether cond is required; kept for parity
        # with TactileEncoder, whose delta head made cond mandatory.
        self.delta_enabled = False
        # Per-dim cond mask, saved WITH the weights so stage 1, stage 2 and the eval server
        # all apply the same one just by loading the renderer. cond_keep=None keeps every dim
        # (the original behaviour). Motivation (2026-10-08): the 12 causal dims are all
        # functions of the robot's own motion (closing speed, dwell, episode time, arm motion);
        # under the scripted demo pace they predict press depth, so the renderer used them as
        # a shortcut and reported "pressed" whenever the policy paused at eval.
        mask = torch.ones(cond_dim)
        if cond_keep is not None:
            mask = torch.zeros(cond_dim); mask[list(cond_keep)] = 1.0
        self.register_buffer("cond_mask", mask, persistent=True)

        self.view_enc = ViewEncoder(vis_dim, vis_width, vis_views, vis_tokens)
        self.pool = AttnPool(vis_width, vis_queries)
        vis_flat = vis_views * vis_queries * vis_width
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_flat, 192), nn.SiLU(), nn.Linear(192, 192))

        self.proprio = nn.Sequential(
            nn.LayerNorm(cond_dim), nn.Linear(cond_dim, 256), nn.SiLU(),
            nn.Linear(256, 256))

        # v_t, v_t - v_anchor, and the proprio code. The anchor difference is what
        # lets a single frame express "how far this episode has moved from its
        # start" without any recurrent state.
        self.fuse = nn.Sequential(
            nn.Linear(256 + 192 * 2, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim), nn.SiLU())

        self.gel_embed = nn.Embedding(num_gels, state_dim)
        nn.init.zeros_(self.gel_embed.weight)
        self.code_head = nn.Sequential(
            nn.Linear(state_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, code_dim))

        self.basis = nn.Parameter(
            torch.zeros(code_dim, TACTILE_CANVAS_CHANNELS, DECODE_HW, DECODE_HW))
        nn.init.trunc_normal_(self.basis, std=0.02)
        # The canvas is -1 (no contact) almost everywhere, so start there rather
        # than at 0: it saves the first few hundred steps and stops the balanced
        # loss from being dominated by a trivially fixable offset.
        self.bias = nn.Parameter(torch.full((TACTILE_CANVAS_CHANNELS,), -1.0))

        self.refine = Refiner(TACTILE_CANVAS_CHANNELS, refine_width, state_dim)

        n = sum(p.numel() for p in self.parameters())
        logger.info("VisualTactileRenderer: %d params (cond_dim=%d, views=%d, code=%d)",
                    n, cond_dim, vis_views, code_dim)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints written before cond_mask existed (every earlier renderer and every
        # stage-2 policy checkpoint) keep this module's CURRENT mask instead of failing
        # strict loading or silently resetting a mask loaded earlier.
        state_dict.setdefault(prefix + "cond_mask", self.cond_mask.detach().clone())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # ------------------------------------------------------------------ config
    def config_dict(self) -> dict:
        """The constructor state that must agree between stage 1 and stage 2.

        ``load_state_dict(strict=True)`` catches shape disagreements but not
        semantic ones -- two configs can share a parameter tree and still render
        different canvases. The trainer compares this dict before loading.
        """
        return dict(layout=self._layout_name, cond_dim=self.cond_dim,
                    num_gels=self.gel_embed.num_embeddings,
                    vis_views=self.vis_views, vis_tokens=self.vis_tokens,
                    vis_dim=self.vis_dim, code_dim=self.code_dim)

    #: What this renderer needs in the batch. ``flexpi._build_tactile_inputs``
    #: reads it rather than testing a config flag, so adding a renderer does not
    #: mean editing the model's input assembly.
    required_sample_keys = frozenset({"tactile_vis", "tactile_cond"})

    @property
    def layout(self) -> LayoutSpec:
        return get_layout(self._layout_name)

    # ------------------------------------------------------------------- pieces
    def _state(self, vis: torch.Tensor, cond: torch.Tensor,
               anchor: Optional[torch.Tensor]) -> torch.Tensor:
        """vis [N,V,P,D], cond [N,C] -> z [N, state_dim]."""
        x = self.view_enc(vis)                                  # [N,V,P,w]
        N, V, P, w = x.shape
        pooled = self.pool(x.reshape(N * V, P, w))              # [N*V,Q,w]
        v = self.vis_proj(pooled.reshape(N, -1))                # [N,192]
        v_anchor = v if anchor is None else anchor
        p = self.proprio(cond * self.cond_mask.to(cond.dtype))   # [N,256]
        if self.training:
            # Branch dropout: each path must be able to stand alone, which is
            # exactly what the task-complementarity measurement demands.
            if self.vis_dropout > 0:
                keep = (torch.rand(N, 1, device=v.device) >= self.vis_dropout).to(v.dtype)
                v, v_anchor = v * keep, v_anchor * keep
            if self.cond_dropout > 0:
                keep = (torch.rand(N, 1, device=p.device) >= self.cond_dropout).to(p.dtype)
                p = p * keep
        return self.fuse(torch.cat([p, v, v - v_anchor], dim=1))

    def _render(self, z: torch.Tensor, gel_idx: int) -> torch.Tensor:
        """z [N, state_dim] -> canvas [N, 3, 128, 128] in [-1, 1]."""
        code = self.code_head(z + self.gel_embed.weight[gel_idx][None])
        low = torch.einsum("nk,kchw->nchw", code, self.basis)
        low = low + self.bias[None, :, None, None]           # [N,3,32,32]
        # The basis carries the canvas; the refiner is a residual on top of it,
        # zero-initialised at the output conv so training starts as pure basis
        # reconstruction and the refiner has to earn any high-frequency detail.
        base = F.interpolate(low, size=(CANVAS_HW, CANVAS_HW),
                             mode="bilinear", align_corners=False)
        return torch.tanh(base + self.refine(low, z))

    # -------------------------------------------------------------- public API
    def compose_gt(self, tactile_gt: torch.Tensor,
                   layout: Optional[LayoutSpec] = None,
                   slot_key_map: Optional[Mapping[str, str]] = None) -> torch.Tensor:
        """Delegates to the same implementation the geometry renderer uses."""
        from .tactile_encoder import TactileEncoder
        return TactileEncoder.compose_gt(self, tactile_gt, layout, slot_key_map)

    def encode_composite(
        self,
        per_gel_inputs: Dict[str, torch.Tensor],
        cond: Optional[torch.Tensor] = None,
        vis: Optional[torch.Tensor] = None,
        layout: Optional[LayoutSpec] = None,
        slot_key_map: Optional[Mapping[str, str]] = None,
        first_frame_only: bool = False,
        vis_anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """-> ``[B, 3, F, H_total, W_total]`` in [-1, 1].

        ``per_gel_inputs`` is accepted for signature parity with
        ``TactileEncoder.encode_composite`` and supplies only the gel keys; this
        renderer reads no per-gel geometry. ``vis`` is ``[B, T, V, P, D]`` frozen
        DINO features and ``cond`` is ``[B, T, cond_dim]`` of FK-derived state.
        """
        if vis is None:
            raise ValueError(
                "VisualTactileRenderer requires `vis` [B,T,V,P,D] frozen DINO "
                "features. Build them with scripts/tactile/build_vis_cache.py and "
                "make sure the dataset passes `tactile_vis` through to the model."
            )
        if cond is None:
            raise ValueError("VisualTactileRenderer requires `cond` [B,T,cond_dim].")

        layout = layout if layout is not None else self.layout
        kmap = layout.resolve_slot_key_map(slot_key_map)
        cam_slots = layout.cam_slots()
        slot_hw_map = layout.slot_hw()

        if first_frame_only:
            vis, cond = vis[:, :1], cond[:, :1]
        B, T_dim = vis.shape[:2]
        N = B * T_dim

        p = next(self.parameters())
        vis_f = vis.reshape(N, *vis.shape[2:]).to(device=p.device, dtype=p.dtype)
        cond_f = cond.reshape(N, cond.shape[-1]).to(device=p.device, dtype=p.dtype)
        if vis_anchor is None:
            # Frame 0 of each window is the anchor; at T=1 this equals v_t and the
            # difference term is exactly zero.
            anchor_src = vis[:, :1].expand(-1, T_dim, -1, -1, -1).reshape(N, *vis.shape[2:])
            anchor_src = anchor_src.to(device=p.device, dtype=p.dtype)
            x = self.view_enc(anchor_src)
            Nv, V, P, w = x.shape
            anchor = self.vis_proj(self.pool(x.reshape(Nv * V, P, w)).reshape(Nv, -1))
        else:
            anchor = vis_anchor.reshape(N, -1).to(device=p.device, dtype=p.dtype)

        z = self._state(vis_f, cond_f, anchor)

        per_gel_5d: Dict[str, torch.Tensor] = {}
        for gi, slot in enumerate(cam_slots):
            canvas = self._render(z, gi)
            H_dst, W_dst = slot_hw_map[slot.key]
            if canvas.shape[-2:] != (H_dst, W_dst):
                canvas = F.interpolate(canvas, size=(H_dst, W_dst),
                                       mode="bilinear", align_corners=False)
            per_gel_5d[kmap[slot.key]] = canvas.unsqueeze(2)

        flat = compose_from_per_cam(per_gel_5d, layout, slot_key_map=kmap).squeeze(2)
        H_total, W_total = layout.composite_hw
        out = (flat.view(B, T_dim, TACTILE_CANVAS_CHANNELS, H_total, W_total)
               .permute(0, 2, 1, 3, 4).contiguous())
        return out.to(dtype=self._torch_dtype)
