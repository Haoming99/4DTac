"""Tiny CPU FlexPi (fp32) with the real FlexPi code paths and synthetic inputs.

Only `build_inputs` is replaced (VAE / DINO / renderer are out of scope for these
tests): everything from noise sampling through MoT, masks, heads and losses is
the production code. Works against both the pre-change and post-change sources
(used by T0 to compare them), so it must only touch APIs that exist in both.
"""
import torch
import torch.nn as nn

HEADS, HD = 2, 24            # attention width 48; HD divisible into the 3D RoPE split
HV, HA, LAYERS = HEADS * HD, 16, 4
IN_DIM, TEXT_DIM, FREQ_DIM, DINO_DIM, ACT_DIM = 4, 24, 16, 16, 32


class _DummyRenderer(nn.Module):
    required_sample_keys = frozenset()
    delta_enabled = False

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self._torch_dtype = torch.float32


def build_tiny(seed=0, tactile_expert=None, hbridge=True, flex=True):
    from flexpi.models.flexpi import FlexPi
    from flexpi.models.wan_video_dit import WanVideoDiT
    from flexpi.models.action_dit import ActionDiT
    from flexpi.models.mot import MoT
    from flexpi.models.helpers.flex_joint import FlexJointConfig

    torch.manual_seed(seed)
    ve = WanVideoDiT(hidden_dim=HV, in_dim=IN_DIM, ffn_dim=64, out_dim=IN_DIM, text_dim=TEXT_DIM,
                     freq_dim=FREQ_DIM, eps=1e-6, patch_size=(1, 2, 2), num_heads=HEADS,
                     attn_head_dim=HD, num_layers=LAYERS, has_image_input=False,
                     seperated_timestep=True)
    ae = ActionDiT(hidden_dim=HA, action_dim=ACT_DIM, ffn_dim=32, text_dim=TEXT_DIM,
                   freq_dim=FREQ_DIM, eps=1e-6, num_heads=HEADS, attn_head_dim=HD,
                   num_layers=LAYERS)
    mot = MoT(mixtures={"video": ve, "action": ae}, mot_checkpoint_mixed_attn=False,
              hbridge_enabled=hbridge, hbridge_bottom_ratio=0.25, hbridge_top_ratio=0.25)
    fj = FlexJointConfig(enabled=flex, p_present_video=1.0, p_present_dino=1.0,
                         p_present_pointmap=0.0, p_present_tactile=1.0,
                         p_jv=1.0, p_jd=1.0, p_jp=0.0, p_jt=1.0,
                         cross_modal_predict_tactile=True)
    m = FlexPi(video_expert=ve, action_expert=ae, mot=mot, vae=nn.Identity(), dino_encoder=None,
               pointmap_encoder=None, tactile_encoder=_DummyRenderer(), text_dim=TEXT_DIM,
               proprio_dim=None, device="cpu", torch_dtype=torch.float32, dino_dim=DINO_DIM,
               composite_layout="tshape_libero_2cam_448x512",
               composite_layout_slot_key_map={"slot_top": "cam_left_wrist",
                                              "slot_bl": "cam_high", "slot_br": "cam_right_wrist"},
               joint_video=True, joint_dino=True, joint_pointmap=False, joint_tactile=True,
               flex_joint=fj, enable_pointmap=False, enable_tactile=True,
               freeze_tactile_encoder=True)
    if tactile_expert is not None:
        from flexpi.tactile.tactile_expert import attach_tactile_expert
        torch.manual_seed(seed + 1)
        attach_tactile_expert(m, init=tactile_expert, hidden_dim=HA, ffn_dim=32)
    m.eval()
    return m


def dino_tpf(m):
    return sum(int(h) * int(w) for (h, w) in m.dino_cam_patches)


def make_inputs(m, B=2, seed=1, F=3, vid_hw=(4, 4), tt_hw=(8, 8)):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    x = r(B, IN_DIM, F, *vid_hw)
    return {
        "input_latents": x,
        "first_frame_latents": x[:, :, 0:1].clone(),
        "fuse_vae_embedding_in_latents": True,
        "context": r(B, 6, TEXT_DIM),
        "context_mask": torch.ones(B, 6, dtype=torch.bool),
        "action": r(B, 8, ACT_DIM),
        "action_is_pad": None,
        "image_is_pad": None,
        "dino_features": r(B, DINO_DIM, F, dino_tpf(m), 1),
        "pointmap_raw": None,
        "tactile_raw": r(B, IN_DIM, F, *tt_hw),
        "tactile_canvas": None,
    }


def patch_inputs(m, inputs):
    m.build_inputs = lambda sample, tiled=False: {k: (v.clone() if torch.is_tensor(v) else v)
                                                    for k, v in inputs.items()}


def joint_impl(m, inp, t_scale=0.5, latents_tactile="same"):
    """One call of the production joint-noise predictor on fixed inputs."""
    B = inp["input_latents"].shape[0]
    t = torch.full((B,), 500.0 * t_scale * 2)
    lt = inp["tactile_raw"] if latents_tactile == "same" else latents_tactile
    return m._predict_joint_noise_unified_impl(
        latents_video=inp["input_latents"], latents_dino=inp["dino_features"],
        latents_pointmap=None, latents_action=inp["action"],
        timestep_video=t, timestep_dino=t, timestep_pointmap=None, timestep_action=t,
        context=inp["context"], context_mask=inp["context_mask"],
        fuse_vae_embedding_in_latents=True,
        latents_tactile=lt, timestep_tactile=(t if lt is not None else None),
    )
