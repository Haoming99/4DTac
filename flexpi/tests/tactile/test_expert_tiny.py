"""Tactile expert ON, tiny CPU model: wiring sanity, T4, T5, T6, fast-path guards."""
import inspect, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny import build_tiny, make_inputs, patch_inputs, joint_impl

RESULTS = {}


def _model(init="random", seed=0):
    m = build_tiny(seed=seed, tactile_expert=init)
    return m, make_inputs(m)


def test_wiring_and_grads():
    m, inp = _model()
    assert m.mot.expert_order == ["video", "tactile", "action"], m.mot.expert_order
    patch_inputs(m, inp); m.train()
    torch.manual_seed(5)
    total, d = m.training_loss({"action": inp["action"]})
    assert torch.isfinite(total), d
    total.backward()
    ex = m.mot.mixtures["tactile"]
    no_grad = [n for n, p in ex.named_parameters() if p.grad is None]
    assert not no_grad, f"unused tactile-expert params (ZeRO hazard): {no_grad[:5]}"
    gn = {n: float(p.grad.norm()) for n, p in ex.named_parameters()}
    assert gn["in_proj.weight"] > 0 and gn["blocks.0.self_attn.q.weight"] > 0 and gn["time_proj.weight"] > 0
    # the video expert must no longer see tactile tokens: its input length excludes St
    RESULTS["wiring"] = {"loss": {k: round(v, 4) for k, v in d.items()},
                         "grad_in_proj": gn["in_proj.weight"]}


def test_t4_absent_tactile_leaves_vdpa_unchanged():
    m, inp = _model()
    m.flex_joint.cross_modal_predict_tactile = False
    m._infer_present_t = False
    with torch.no_grad():
        pv, pd, _, pa, pt = joint_impl(m, inp)                       # T present in layout but masked out
        qv, qd, _, qa, qt = joint_impl(m, inp, latents_tactile=None)  # St = 0
    assert qt is None
    errs = {k: float((x - y).abs().max()) for k, x, y in (("video", pv, qv), ("dino", pd, qd), ("action", pa, qa))}
    RESULTS["T4_max_abs_diff"] = errs
    for k, e in errs.items():
        assert e < 1e-5, (k, e)


def test_t5_mask_invariants():
    m, inp = _model()
    B = 2
    Sv, tpf = 3 * 4, 4                       # video: 3 latent frames of 2x2 tokens
    from _tiny import dino_tpf
    dtpf = dino_tpf(m); Sd = 3 * dtpf
    ttpf = 16; St = 3 * ttpf; Sa = 8
    checks = {}
    for jt in (True, False):
        for pt, cm in ((True, False), (False, False), (False, True)):
            m.joint_tactile = jt; m._infer_present_t = pt
            m.flex_joint.cross_modal_predict_tactile = cm
            M = m._build_mot_attention_mask_unified(Sv, Sa, Sd, 0, tpf, dtpf, 0, torch.device("cpu"),
                                                   tactile_seq_len=St, tactile_tokens_per_frame=ttpf)
            t0, t1 = Sv + Sd, Sv + Sd + St; a0 = t1
            ok = {
                "ff_t_not_see_rem_t": not M[t0:t0 + ttpf, t0 + ttpf:t1].any(),
                "visual_and_tactile_never_read_action": not M[:a0, a0:].any(),
                "action_sees_ff_t": bool(M[a0:, t0:t0 + ttpf].all()) if pt else not M[a0:, t0:t0 + ttpf].any(),
                "action_rem_t_iff_jt": (bool(M[a0:, t0 + ttpf:t1].all()) == (jt and (pt or cm))),
            }
            if not pt and not cm:
                ok["absent_noncm_isolated"] = not M[t0:t1, :].any() and not M[:, t0:t1].any()
            checks[(jt, pt, cm)] = ok
            assert all(ok.values()), ((jt, pt, cm), ok)
    # the joint sequence fed to MoT really is [V|D|P|T|A]: MoT.forward validates
    # mask size == concatenated length, and expert order puts tactile before action
    m.joint_tactile = True; m._infer_present_t = True
    with torch.no_grad():
        joint_impl(m, inp)
    RESULTS["T5"] = {str(k): all(v.values()) for k, v in checks.items()}


def test_t6_action_invariant_to_rem_t_when_jt_off():
    m, inp = _model()
    m.joint_tactile = False
    pert = inp["tactile_raw"].clone()
    pert[:, :, 1:] += 3.0 * torch.randn_like(pert[:, :, 1:])
    with torch.no_grad():
        a0 = joint_impl(m, inp)[3]
        a1 = joint_impl(m, inp, latents_tactile=pert)[3]
        m.joint_tactile = True
        b0 = joint_impl(m, inp)[3]
        b1 = joint_impl(m, inp, latents_tactile=pert)[3]
    RESULTS["T6"] = {"jt_off_max_abs_diff": float((a0 - a1).abs().max()),
                     "jt_on_max_abs_diff(sensitivity)": float((b0 - b1).abs().max())}
    assert torch.equal(a0, a1), RESULTS["T6"]
    assert (b0 - b1).abs().max() > 1e-4, RESULTS["T6"]


def test_fast_paths_refuse():
    m, _ = _model()
    for fn in ("_forward_joint_inner", "prefill_video_cache", "forward_action_with_video_cache",
               "_prefill_video_cache_inner", "_forward_action_with_video_cache_inner",
               "prefill_joint_anchor_kv", "decode_joint_noisy"):
        f = getattr(m.mot, fn)
        n = sum(1 for p in inspect.signature(f).parameters.values() if p.default is inspect._empty)
        try:
            f(*([None] * n))
        except NotImplementedError:
            continue
        raise AssertionError(f"{fn} did not refuse the tactile expert")
    RESULTS["fast_paths_refuse"] = True


if __name__ == "__main__":
    for t in (test_wiring_and_grads, test_t4_absent_tactile_leaves_vdpa_unchanged, test_t5_mask_invariants,
              test_t6_action_invariant_to_rem_t_when_jt_off, test_fast_paths_refuse):
        t(); print("PASS", t.__name__)
    print(RESULTS)
