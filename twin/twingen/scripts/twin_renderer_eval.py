#!/usr/bin/env python
"""Held-out gate for the twin stage-1 renderer. train_renderer_stage1_v2.py scores one middle window per held-out
episode, which for Cups1000_C falls between the two grasps (no contact) and makes the cup skill degenerate. This
scores EVERY non-overlapping 33-frame window (9 frames at stride 4, the stage-2 sampling) of the held-out episodes
(the trainer's split: the last --holdout episodes of each root), against the trainer's own baseline (per-task mean
canvas over the first 30 training episodes):
  skill S = 1 - L1_contact(renderer) / L1_contact(task mean), on target-contact pixels (d > -0.5), per task;
  plus the d correlation, shear L1 / correlation inside contact (the trainer's rule) and frame-level contact
  agreement (predicted vs target contact area > 1 %).
Gate: macro S >= 0.50 and every task >= 0.30.  Run with the flexpi env, PYTHONPATH=<4D-Tactile-WAM>/flexpi/src.
  python twin_renderer_eval.py --data-root data/twin/tactile/stage1 --ckpt .../renderer_final.pt --holdout 50
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--holdout", type=int, default=50); ap.add_argument("--vis-dir", default="moge_tac")
ap.add_argument("--out", default=None); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("s1", str(Path(__file__).resolve().parents[3] / "scripts" / "tactile" / "train_renderer.py"))
S1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S1)
from flexpi.models.visual_tactile_encoder import VisualTactileRenderer

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
kw = dict(ck["encoder_kwargs"]); keep = [i for i, v in enumerate(ck["state_dict"]["cond_mask"].tolist()) if v > 0]
model = VisualTactileRenderer(cond_keep=keep, cond_dim=kw["cond_dim"], code_dim=kw["code_dim"], vis_views=kw["vis_views"],
                              vis_tokens=kw["vis_tokens"], vis_dim=kw["vis_dim"]).to(a.device)
model.load_state_dict(ck["state_dict"], strict=True); model.eval()
roots = sorted(p for p in Path(a.data_root).glob("univtac_*_lerobot") if (p / a.vis_dir).is_dir())
span = (S1.NUM_FRAMES - 1) // S1.FREQ_RATIO * S1.FREQ_RATIO + 1
res = {"ckpt": a.ckpt, "holdout": a.holdout, "tasks": {}}
with torch.no_grad():
    for root in roots:
        eps = sorted(int(p.stem.split("_")[1]) for p in (root / "pseudo_tactile_gt").glob("episode_*.npy"))
        test, train = eps[-a.holdout:], eps[:-a.holdout]
        base = torch.from_numpy(np.mean([np.load(root / "pseudo_tactile_gt" / f"episode_{e:06d}.npy").astype(np.float32).mean(0)
                                         for e in train[:30]], axis=0)).to(a.device)          # [2,3,128,128]
        l1c = l1b = n_c = 0.0; cors = []; agree = n_f = 0; n_w = 0; l1s = n_s = 0.0; scors = []
        for e in test:
            pose = np.load(root / "gel_pose" / f"episode_{e:06d}.npy").astype(np.float32)
            vis_all = np.load(root / a.vis_dir / f"episode_{e:06d}.npy", mmap_mode="r")
            tgt_all = np.load(root / "pseudo_tactile_gt" / f"episode_{e:06d}.npy", mmap_mode="r")
            feats = S1.causal_features(pose); n = len(pose)
            for lo in range(0, n - span + 1, span):
                sel = lo + np.arange(0, S1.NUM_FRAMES, S1.FREQ_RATIO)
                cond = torch.from_numpy(np.concatenate([pose[sel], feats[sel]], 1))[None].to(a.device)
                vis = np.asarray(vis_all[sel], np.float32)
                vis = torch.from_numpy(vis.transpose(0, 2, 1, 3, 4).reshape(vis.shape[0], vis.shape[2], -1, vis.shape[4]))[None].to(a.device)
                tgt = torch.from_numpy(np.asarray(tgt_all[sel], np.float32))[None].to(a.device)            # [1,9,2,3,128,128]
                pred = S1.per_gel(model.encode_composite({}, cond=cond, vis=vis)).float()
                d_p, d_t, d_b = pred[..., 0, :, :], tgt[..., 0, :, :], base[None, None, :, 0].expand_as(tgt[..., 0, :, :])
                c = d_t > S1.CONTACT_THRESHOLD
                if c.any():
                    l1c += float((d_p - d_t).abs()[c].sum()); l1b += float((d_b - d_t).abs()[c].sum()); n_c += float(c.sum())
                if d_t.std() > 1e-6 and d_p.std() > 1e-6:
                    cors.append(float(torch.corrcoef(torch.stack([d_p.reshape(-1), d_t.reshape(-1)]))[0, 1]))
                cc = c.unsqueeze(-3).expand_as(tgt[..., 1:, :, :])          # shear scored inside contact only (trainer rule)
                if cc.any():
                    sp, stt = pred[..., 1:, :, :][cc], tgt[..., 1:, :, :][cc]
                    l1s += float((sp - stt).abs().sum()); n_s += float(cc.sum())
                    if sp.std() > 1e-6 and stt.std() > 1e-6:
                        scors.append(float(torch.corrcoef(torch.stack([sp, stt]))[0, 1]))
                pa = (d_p > S1.CONTACT_THRESHOLD).float().mean(dim=(-1, -2)) > 0.01; ta = c.float().mean(dim=(-1, -2)) > 0.01
                agree += int((pa == ta).sum()); n_f += int(pa.numel()); n_w += 1
        skill = 1.0 - l1c / max(l1b, 1e-9) if n_c else float("nan")
        name = root.name[8:-8]
        res["tasks"][name] = {"episodes": len(test), "windows": n_w, "contact_px": int(n_c), "l1_contact": l1c / max(n_c, 1), "l1_task_mean": l1b / max(n_c, 1),
                              "skill": skill, "corr_d": float(np.mean(cors)) if cors else float("nan"), "frame_contact_agreement": agree / max(n_f, 1),
                              "shear_l1_in_contact": l1s / max(n_s, 1), "shear_corr_in_contact": float(np.mean(scors)) if scors else float("nan")}
        print(f"{name:10s} {len(test)} held-out episodes, {n_w} windows, {int(n_c):,} contact px: L1 {l1c/max(n_c,1):.4f} vs task mean {l1b/max(n_c,1):.4f} "
              f"-> skill {skill:+.3f}; d corr {res['tasks'][name]['corr_d']:+.3f}; shear in contact L1 {l1s/max(n_s,1):.4f} corr {res['tasks'][name]['shear_corr_in_contact']:+.3f}; "
              f"frame contact agreement {100*agree/max(n_f,1):.1f} %", flush=True)
sk = [v["skill"] for v in res["tasks"].values()]
res["macro_skill"] = float(np.mean(sk)); res["pass"] = bool(res["macro_skill"] >= 0.50 and min(sk) >= 0.30)
print(f"macro skill {res['macro_skill']:+.3f} -> {'PASS' if res['pass'] else 'FAIL'} (gate: macro >= 0.50, every task >= 0.30)", flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
