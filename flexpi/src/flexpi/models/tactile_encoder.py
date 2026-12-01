"""Pseudo-tactile gel canvas: cached MoGe-3 geometry -> (d, sx, sy) -> composite.

This is the trained head of the pseudo-tactile upper-stream. It is the tactile
analogue of ``pointmap_encoder.PointmapEncoder``, with one deliberate
difference: the pointmap encoder is pure tensor math and therefore always
frozen, while this module carries a small number of parameters (~2M) because
the mapping from local geometry to a gel response is learned, not analytic.

The split between offline and online is the load-bearing design decision:

  * OFFLINE (``scripts/tactile/label_tactile_geom.py``, separate venv):
    frozen MoGe-3 turns each camera's RGB into a metric point map + normals,
    the views are fused into the gel frame using FK, and a NOMINAL gel grid is
    sampled. What lands on disk is *geometry* -- ``[T, 4, 128, 128]`` of
    (signed distance along the gel normal, surface normal xyz) per gel.
    MoGe never runs during training: it needs ``numpy>=2`` (FlexPi pins
    1.26.4) and costs ~180ms/image, either of which alone would rule it out.

  * ONLINE (this module): a delta-head predicts a 6-DoF residual on the gel
    pose and RE-SAMPLES the cached patch accordingly, then a per-finger conv
    head renders (d, sx, sy). Caching geometry rather than the finished canvas
    is what keeps both of those trainable -- caching the canvas would freeze
    the whole branch into a preprocessing step.

The rendered canvas goes through the SAME frozen WAN VAE that encodes the RGB
composite, so tactile latents land 1:1 with video latents -- the property the
pointmap stream relies on, and the reason no new MoT expert is needed.

Channel conventions
-------------------
Cached geometry ``G[:, 0]``  signed distance to the nearest fused surface along
                             the gel normal, metres, +ve = surface is outside
                             the gel (no contact), -ve = penetration.
Cached geometry ``G[:, 1:4]`` unit surface normal, gel frame.
Canvas output    ``(d, sx, sy)`` penetration depth and in-plane shear, each
                             affinely mapped to [-1, 1] by FIXED bounds -- the
                             same treatment ``PointmapEncoder`` gives XYZ, and
                             what the WAN VAE expects.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from flexpi.composite_layouts import LayoutSpec, get_layout
from flexpi.per_cam_compose import compose_from_per_cam
from flexpi.utils.logging_config import get_logger

logger = get_logger(__name__)

TACTILE_GEOM_CHANNELS = 4          # (signed distance, nx, ny, nz)
TACTILE_CANVAS_CHANNELS = 3        # (d, sx, sy)


class GelDeltaHead(nn.Module):
    """Predict a 6-DoF residual on the nominal gel pose, as a resample of the patch.

    The offline pass sampled the fused point cloud on a *nominal* gel grid
    placed by forward kinematics. FK, hand-eye calibration and MoGe's own metric
    scale all carry error, so the nominal grid is not exactly where the gel is.
    Re-querying at a corrected pose would mean re-running MoGe; instead we apply
    a first-order correction to the cached patch, which is differentiable and
    costs one ``grid_sample``:

      * in-plane (dx, dy, dtheta) -> affine resample of the patch
      * out-of-plane dz           -> additive shift of the distance channel
      * tilt (rx, ry)             -> a linear depth ramp across the patch

    This is the ``+ delta`` in the architecture diagram. It is deliberately a
    correction, not a free transform: ``delta_scale`` caps it so the head cannot
    wander away from the FK prior and turn the branch into an unconstrained 2D
    image model.
    """

    def __init__(
        self,
        cond_dim: int,
        hidden: int = 128,
        delta_scale_m: float = 0.005,      # 5 mm of translation authority
        delta_scale_rad: float = 0.05,     # ~3 degrees of rotation authority
    ):
        super().__init__()
        self.delta_scale_m = float(delta_scale_m)
        self.delta_scale_rad = float(delta_scale_rad)
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )
        # Zero-init the last layer: training starts exactly at the FK prior and
        # earns any deviation. Same rationale as a zero-init residual branch.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, geom: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``geom`` [N, 4, H, W], ``cond`` [N, cond_dim] -> resampled [N, 4, H, W]."""
        N, C, H, W = geom.shape
        raw = self.net(cond)                                   # [N, 6]
        trans = torch.tanh(raw[:, :3]) * self.delta_scale_m     # dx, dy, dz (m)
        rot = torch.tanh(raw[:, 3:]) * self.delta_scale_rad     # rx, ry, dtheta (rad)

        # --- in-plane: affine resample -------------------------------------
        # Patch spans the gel's physical extent, so a metric dx maps to a
        # normalized-grid offset of 2*dx/extent. `gel_extent_m` is folded into
        # delta_scale_m by the caller's choice of units; we treat the patch as
        # spanning [-1, 1] and scale translation by a fixed patch-relative gain.
        cos_t = torch.cos(rot[:, 2])
        sin_t = torch.sin(rot[:, 2])
        zeros = torch.zeros_like(cos_t)
        # 2x3 affine: rotation about patch centre + translation.
        theta = torch.stack([
            torch.stack([cos_t, -sin_t, trans[:, 0] / self.delta_scale_m * 0.02 + zeros], dim=-1),
            torch.stack([sin_t,  cos_t, trans[:, 1] / self.delta_scale_m * 0.02 + zeros], dim=-1),
        ], dim=1)                                               # [N, 2, 3]
        grid = F.affine_grid(theta, size=(N, C, H, W), align_corners=False)
        out = F.grid_sample(
            geom, grid, mode="bilinear",
            padding_mode="border",      # border, not zeros: a zero distance would
                                        # read as "surface exactly at the gel".
            align_corners=False,
        )

        # --- out-of-plane: shift + tilt ramp on the distance channel --------
        ys = torch.linspace(-1.0, 1.0, H, device=geom.device, dtype=geom.dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=geom.device, dtype=geom.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ramp = (
            trans[:, 2].view(N, 1, 1)
            + rot[:, 0].view(N, 1, 1) * gy.unsqueeze(0)
            + rot[:, 1].view(N, 1, 1) * gx.unsqueeze(0)
        )
        dist = out[:, 0:1] + ramp.unsqueeze(1)
        return torch.cat([dist, out[:, 1:]], dim=1)


class GelResponseHead(nn.Module):
    """Local geometry (+ its temporal difference) -> (d, sx, sy), in [-1, 1].

    Weights are shared across gels; a learned per-gel embedding is added as a
    bias plane so the two fingers can differ (they see mirrored geometry) without
    paying for two heads. Temporal differences are fed alongside the static
    geometry because shear is a *motion* quantity -- a static depth map cannot
    determine it.
    """

    def __init__(self, num_gels: int = 4, width: int = 64, cond_dim: int = 0):
        super().__init__()
        in_ch = TACTILE_GEOM_CHANNELS * 2        # geometry + temporal difference
        self.gel_embed = nn.Embedding(num_gels, in_ch)
        nn.init.zeros_(self.gel_embed.weight)
        # FiLM on the gel pose. Without this the response head NEVER sees `cond`
        # -- the pose reached the module only through GelDeltaHead, whose single
        # output is a +/-5 mm, +/-0.05 rad nudge to the sampling grid. That is a
        # geometric correction, not a signal the response can be a function of,
        # which is why ablating the pose moved canvas L1 by 0.1%.
        #
        # It matters because the pose carries the GRIPPER OPENING, and gel
        # separation predicts mean penetration depth at |corr| 0.78-0.98 within
        # every task whose object width is fixed (lift_can is the lone exception
        # at -0.06, because it swaps three can diameters between episodes).
        # Penetration along the gel normal is also the binding error direction:
        # 3 mm of normal error costs 0.19 -> 0.52 contact L1, while 5 mm of
        # tangential error costs only 0.19 -> 0.23.
        self.cond_dim = int(cond_dim)
        if self.cond_dim > 0:
            self.film = nn.Sequential(
                nn.Linear(self.cond_dim, 64), nn.SiLU(), nn.Linear(64, 2 * width),
            )
            nn.init.zeros_(self.film[-1].weight)   # start as identity: gamma=1, beta=0
            nn.init.zeros_(self.film[-1].bias)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 5, padding=2),
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv2d(width, TACTILE_CANVAS_CHANNELS, 3, padding=1),
        )

    def forward(self, geom: torch.Tensor, geom_prev: torch.Tensor, gel_idx: int,
                cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``geom``/``geom_prev`` [N, 4, H, W] -> canvas [N, 3, H, W] in [-1, 1]."""
        x = torch.cat([geom, geom - geom_prev], dim=1)
        emb = self.gel_embed.weight[gel_idx].view(1, -1, 1, 1)
        x = x + emb
        if self.cond_dim > 0 and cond is not None:
            # FiLM after the first conv block, so the pose modulates features
            # rather than being concatenated as a constant plane.
            h = self.net[2](self.net[1](self.net[0](x)))
            g, b = self.film(cond).chunk(2, dim=1)
            h = h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
            for layer in self.net[3:]:
                h = layer(h)
            return torch.tanh(h)
        return torch.tanh(self.net(x))


class TactileEncoder(nn.Module):
    """Cached gel geometry -> composite tactile canvas in the registered layout.

    Mirrors ``PointmapEncoder.encode_composite``'s contract: takes a per-gel
    dict keyed by dataset key, returns ``[B, 3, F, H_total, W_total]`` in
    [-1, 1] ready for the frozen WAN VAE. Unlike the pointmap encoder it holds
    parameters, so it is NOT added to the model's frozen-module list.
    """

    def __init__(
        self,
        layout: str = "tactile_gel_256x256",
        cond_dim: int = 32,
        num_gels: int = 4,
        delta_enabled: bool = True,
        delta_scale_m: float = 0.005,
        delta_scale_rad: float = 0.05,
        head_width: int = 64,
        torch_dtype: torch.dtype = torch.float32,
        response_cond: bool = False,
    ):
        super().__init__()
        self._layout_name = layout
        self._torch_dtype = torch_dtype
        self.delta_enabled = bool(delta_enabled)
        # Off by default so existing checkpoints load unchanged.
        self.response_cond = bool(response_cond)
        self.delta_head = (
            GelDeltaHead(cond_dim, delta_scale_m=delta_scale_m, delta_scale_rad=delta_scale_rad)
            if delta_enabled else None
        )
        self.response_head = GelResponseHead(
            num_gels=num_gels, width=head_width,
            cond_dim=(cond_dim if response_cond else 0),
        )

    # ------------------------------------------------------------------
    #: See VisualTactileRenderer.required_sample_keys.
    required_sample_keys = frozenset({"tactile_geom", "tactile_cond"})

    @property
    def layout(self) -> LayoutSpec:
        return get_layout(self._layout_name)

    def compose_gt(
        self,
        tactile_gt: torch.Tensor,
        layout: Optional[LayoutSpec] = None,
        slot_key_map: Optional[Mapping[str, str]] = None,
    ) -> torch.Tensor:
        """``[B, F, n_gel, 3, H, W]`` -> ``[B, 3, F, H_total, W_total]``.

        Runs the physics-rendered target through the SAME layout compose the
        prediction uses, so the supervision loss cannot silently compare two
        differently-tiled canvases (and so black slots agree at -1.0).
        """
        layout = layout if layout is not None else self.layout
        kmap = layout.resolve_slot_key_map(slot_key_map)
        cam_slots = layout.cam_slots()
        B, F_dim = tactile_gt.shape[:2]
        slot_hw_map = layout.slot_hw()
        per_gel_5d: Dict[str, torch.Tensor] = {}
        for gi, slot in enumerate(cam_slots):
            tile = tactile_gt[:, :, gi].reshape(
                B * F_dim, TACTILE_CANVAS_CHANNELS, *tactile_gt.shape[-2:])
            H_dst, W_dst = slot_hw_map[slot.key]
            if tile.shape[-2:] != (H_dst, W_dst):
                tile = F.interpolate(
                    tile, size=(H_dst, W_dst), mode="bilinear", align_corners=False)
            per_gel_5d[kmap[slot.key]] = tile.unsqueeze(2)
        flat = compose_from_per_cam(per_gel_5d, layout, slot_key_map=kmap).squeeze(2)
        H_total, W_total = layout.composite_hw
        return (
            flat.view(B, F_dim, TACTILE_CANVAS_CHANNELS, H_total, W_total)
            .permute(0, 2, 1, 3, 4).contiguous()
        )

    def encode_composite(
        self,
        per_gel_geom: Dict[str, torch.Tensor],
        cond: Optional[torch.Tensor] = None,
        layout: Optional[LayoutSpec] = None,
        slot_key_map: Optional[Mapping[str, str]] = None,
        first_frame_only: bool = False,
    ) -> torch.Tensor:
        """Render the tactile canvas.

        Args:
            per_gel_geom: ``{gel_key: [B, T, 4, H, W]}`` cached MoGe geometry.
            cond: ``[B, T, cond_dim]`` conditioning for the delta head
                (proprio + gel pose). Required when ``delta_enabled``.
            first_frame_only: encode only frame 0 (the deploy anchor path).

        Returns:
            ``[B, 3, F, H_total, W_total]`` in [-1, 1].
        """
        layout = layout if layout is not None else self.layout
        kmap = layout.resolve_slot_key_map(slot_key_map)
        cam_slots = layout.cam_slots()
        gel_names = [kmap[s.key] for s in cam_slots]

        missing = [n for n in gel_names if n not in per_gel_geom]
        if missing:
            raise KeyError(
                f"per_gel_geom missing gels {missing}; got {list(per_gel_geom)}"
            )

        ref = per_gel_geom[gel_names[0]]
        if ref.ndim != 5:
            raise ValueError(
                f"per_gel_geom['{gel_names[0]}'] must be [B, T, C, H, W]; "
                f"got {tuple(ref.shape)}"
            )
        B, T_src = ref.shape[:2]
        F_dim = 1 if first_frame_only else T_src

        if self.delta_enabled:
            if cond is None:
                raise ValueError("`cond` is required when delta_enabled=True.")
            cond = cond[:, :F_dim]

        slot_hw_map = layout.slot_hw()
        per_gel_5d: Dict[str, torch.Tensor] = {}

        for gel_idx, slot in enumerate(cam_slots):
            name = gel_names[gel_idx]
            # Follow this module's own parameter dtype. DeepSpeed casts every
            # parameter to bf16 when it wraps the model, so pinning fp32 here
            # would guarantee a dtype mismatch under ZeRO. bf16 is fine: the
            # cached geometry is RELIEF, already normalized to [-1, 1] offline,
            # so the values are O(1) rather than the O(1e-3) metres an absolute
            # signed distance would carry.
            _p = self.response_head.gel_embed.weight
            geom = per_gel_geom[name][:, :F_dim].to(device=_p.device, dtype=_p.dtype)
            # Previous frame for the temporal difference; frame 0 differences
            # against itself, so a static first frame yields zero shear rather
            # than a spurious edge.
            geom_prev = torch.cat([geom[:, :1], geom[:, :-1]], dim=1)

            Bf = B * F_dim
            _, _, C, H, W = geom.shape
            geom = geom.reshape(Bf, C, H, W)
            geom_prev = geom_prev.reshape(Bf, C, H, W)

            cond_f = None
            if cond is not None:
                cond_f = cond.reshape(Bf, cond.shape[-1]).to(
                    device=geom.device, dtype=geom.dtype)
            if self.delta_enabled:
                geom = self.delta_head(geom, cond_f)
                geom_prev = self.delta_head(geom_prev, cond_f)

            _c = cond_f if (cond is not None and self.response_cond) else None
            canvas = self.response_head(geom, geom_prev, gel_idx, _c)      # [Bf,3,H,W]

            H_dst, W_dst = slot_hw_map[slot.key]
            if (H, W) != (H_dst, W_dst):
                canvas = F.interpolate(
                    canvas, size=(H_dst, W_dst), mode="bilinear", align_corners=False,
                )
            per_gel_5d[name] = canvas.unsqueeze(2)                         # [Bf,3,1,H,W]

        composite_flat = compose_from_per_cam(
            per_gel_5d, layout, slot_key_map=kmap,
        ).squeeze(2)

        H_total, W_total = layout.composite_hw
        composite = (
            composite_flat.view(B, F_dim, TACTILE_CANVAS_CHANNELS, H_total, W_total)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )
        return composite.to(dtype=self._torch_dtype)
