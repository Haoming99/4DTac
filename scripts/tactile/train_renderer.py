#!/usr/bin/env python3
"""4DTac Stage 1: train the visual-tactile renderer against the Stage-0 canvas.

Inputs are all deploy-available: MoGe-3 geometry tokens of two camera views
expressed in the gel-pad frame (``moge_tac/``, from build_moge_cache.py or
libero_moge_cache.py) and the FK-derived gel state (``gel_pose/``). The target
is the Stage-0 pseudo-tactile canvas (``pseudo_tactile_gt/``), built offline
from privileged simulator geometry and never used at inference. Recorded
tactile is not read at any point.

Released configuration (the defaults below):

    python scripts/tactile/train_renderer.py --vis-dir moge_tac --cond-keep geom

Metrics are reported as skill against the per-task mean canvas,

    S = 1 - l1_contact(model) / l1_contact(per-task mean)

because a renderer can look good against a flat canvas while only having
learned which task it is in. Loss and metrics are computed on the per-gel tiles
(not the 256x256 composite), and the depth term is balanced between the
contact and no-contact regimes.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "flexpi" / "src"))
from flexpi.models.visual_tactile_encoder import VisualTactileRenderer  # noqa: E402

CONTACT_THRESHOLD = -0.5
NUM_FRAMES = 33          # must match data.train.num_frames
FREQ_RATIO = 4           # -> 9 video frames at stride 4
N_CAUSAL = 12            # derived causal features appended to the 14-D gel pose
COND_DIM = 14 + N_CAUSAL


def causal_features(pose: np.ndarray) -> np.ndarray:
    """[n,14] episode gel poses -> [n, N_CAUSAL], each strictly causal.

    Everything here is a function of the episode PREFIX, so the server can compute
    the identical vector from its own rollout history. The previous implementation
    accumulated over the 9 sampled frames of a randomly-offset window, which made
    ``sep_min`` a window statistic rather than the running object-width proxy its
    documentation claimed.
    """
    sep = np.linalg.norm(pose[:, 0:3] - pose[:, 7:10], axis=1)
    dsep = np.diff(sep, prepend=sep[:1])
    sep_min = np.minimum.accumulate(sep)
    sep_max = np.maximum.accumulate(sep)
    ema = []
    for tau in (2.0, 8.0, 32.0):
        a = 1.0 / tau
        e = np.empty_like(sep); acc = sep[0]
        for i, s in enumerate(sep):
            acc += a * (s - acc); e[i] = acc
        ema.append(e)
    d_ema2 = np.diff(ema[0], prepend=ema[0][:1])
    t_norm = np.clip(np.arange(len(sep)) / 100.0, 0.0, 2.0)
    since_min = np.arange(len(sep)) - np.maximum.accumulate(
        np.where(sep <= sep_min + 1e-12, np.arange(len(sep)), 0))
    mid = (pose[:, 0:3] + pose[:, 7:10]) * 0.5
    dmid = np.linalg.norm(np.diff(mid, axis=0, prepend=mid[:1]), axis=1)
    feats = np.stack([sep * 10, dsep * 100, sep_min * 10, (sep - sep_min) * 100,
                      sep_max * 10, ema[0] * 10, ema[1] * 10, ema[2] * 10,
                      d_ema2 * 100, t_norm, since_min / 50.0, dmid * 100], axis=1)
    return feats.astype(np.float32)


class WindowDataset(Dataset):
    """9 frames at stride 4 from a 33-frame window, matching stage 2's sampling."""

    def __init__(self, roots, holdout: int, split: str, aux: bool,
                 vis_dir: str = "moge_tac"):
        self.split, self.aux, self.vis_dir = split, aux, vis_dir
        self.span = (NUM_FRAMES - 1) // FREQ_RATIO * FREQ_RATIO + 1
        self.items = []
        for ti, root in enumerate(roots):
            eps = sorted(int(p.stem.split("_")[1])
                         for p in (root / "pseudo_tactile_gt").glob("episode_*.npy"))
            test = set(eps[-holdout:])
            for e in eps:
                if (e in test) != (split == "val"):
                    continue
                n = len(np.load(root / "gel_pose" / f"episode_{e:06d}.npy",
                                mmap_mode="r"))
                if n >= self.span:
                    self.items.append((root, e, n, ti))
        self.n_tasks = len(roots)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        root, ep, n, ti = self.items[i]
        lo = ((n - self.span) // 2 if self.split == "val"
              else random.randint(0, n - self.span))
        sel = lo + np.arange(0, NUM_FRAMES, FREQ_RATIO)

        pose = np.asarray(np.load(root / "gel_pose" / f"episode_{ep:06d}.npy",
                                  mmap_mode="r"), dtype=np.float32)
        cond = np.concatenate([pose[sel], causal_features(pose)[sel]], axis=1)
        vis = np.asarray(np.load(root / self.vis_dir / f"episode_{ep:06d}.npy",
                                 mmap_mode="r")[sel], dtype=np.float32)
        # moge_tac is [T, gel, view, token, C] -- one geometry grid PER GEL, because
        # the points are expressed in each pad's own frame. dino_tac has no gel axis
        # (appearance is gel-agnostic). Collapse the gel axis into the token axis so
        # both caches present the renderer with [T, V, P, C].
        if vis.ndim == 5:
            vis = vis.transpose(0, 2, 1, 3, 4).reshape(
                vis.shape[0], vis.shape[2], -1, vis.shape[4])
        tgt = np.asarray(np.load(root / "pseudo_tactile_gt" / f"episode_{ep:06d}.npy",
                                 mmap_mode="r")[sel], dtype=np.float32)
        out = [torch.from_numpy(vis), torch.from_numpy(cond), torch.from_numpy(tgt),
               torch.tensor(ti)]
        if self.aux:
            g = np.asarray(np.load(root / "gel_geom_gt" / f"episode_{ep:06d}.npy",
                                   mmap_mode="r")[sel], dtype=np.float32)
            out.append(torch.from_numpy(g))
        return tuple(out)


def per_gel(pred_composite: torch.Tensor) -> torch.Tensor:
    """[B,3,T,256,256] -> [B,T,2,3,128,128], undoing the layout compose.

    The two real gels occupy the top row of tactile_gel_256x256; the bottom row is
    a constant -1 in both prediction and target and must not enter any average.
    """
    B, C, T = pred_composite.shape[:3]
    top = pred_composite[:, :, :, :128]
    gl, gr = top[..., :128], top[..., 128:]
    return torch.stack([gl, gr], dim=2).permute(0, 3, 2, 1, 4, 5).contiguous()


def sobel(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    return torch.cat([F.conv2d(x, kx, padding=1), F.conv2d(x, ky, padding=1)], 1)


def losses(pred: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """pred/tgt [B,T,2,3,128,128] -> scalar loss and a metric dict."""
    p = pred.reshape(-1, 3, 128, 128)
    t = tgt.reshape(-1, 3, 128, 128)
    d_p, d_t = p[:, :1], t[:, :1]
    contact = d_t > CONTACT_THRESHOLD

    err = (d_p - d_t).abs()
    l_c = err[contact].mean() if contact.any() else err.sum() * 0
    l_n = err[~contact].mean() if (~contact).any() else err.sum() * 0
    l_shear = (p[:, 1:] - t[:, 1:]).abs().mean()
    l_grad = (sobel(d_p) - sobel(d_t)).abs().mean()
    # Mean penetration per (frame, gel): the scalar that actually transfers to a
    # controller, and the one a blurry pixel loss is happy to get wrong.
    l_pen = (d_p.mean(dim=(1, 2, 3)) - d_t.mean(dim=(1, 2, 3))).abs().mean()

    total = (l_c + l_n) + 2.0 * l_shear + 0.5 * l_grad + 0.5 * l_pen
    return total, {"l1_contact": l_c.detach(), "l1_nocontact": l_n.detach(),
                   "l1_shear": l_shear.detach(), "l1_grad": l_grad.detach(),
                   "l1_pen": l_pen.detach()}


@torch.no_grad()
def evaluate(model, loader, device, task_mean: torch.Tensor, n_tasks: int):
    model.eval()
    acc = {k: torch.zeros(n_tasks, device=device) for k in
           ("l1_contact", "base_contact", "n", "l1_shear", "n_sh")}
    corr_num, corr_n = torch.zeros(n_tasks, device=device), torch.zeros(n_tasks, device=device)
    sh_num, sh_n = torch.zeros(n_tasks, device=device), torch.zeros(n_tasks, device=device)
    for batch in loader:
        vis, cond, tgt, ti = [b.to(device) for b in batch[:4]]
        pred = per_gel(model.encode_composite({}, cond=cond, vis=vis))
        for k in range(n_tasks):
            m = ti == k
            if not m.any():
                continue
            pt, tt = pred[m], tgt[m]
            base = task_mean[k].to(device).expand_as(tt)
            d_t = tt[..., 0, :, :]
            c = d_t > CONTACT_THRESHOLD
            if c.any():
                acc["l1_contact"][k] += (pt[..., 0, :, :] - d_t).abs()[c].sum()
                acc["base_contact"][k] += (base[..., 0, :, :] - d_t).abs()[c].sum()
                acc["n"][k] += c.sum()
            a, b = pt[..., 0, :, :].reshape(-1), d_t.reshape(-1)
            if a.std() > 1e-6 and b.std() > 1e-6:
                corr_num[k] += torch.corrcoef(torch.stack([a, b]))[0, 1]
                corr_n[k] += 1
            # Shear, scored inside contact only -- outside it the target is 0 by
            # construction (the bulge is gated), so including it would report a
            # correlation dominated by agreeing about zeros.
            sp = pt[..., 1:, :, :]; st = tt[..., 1:, :, :]
            cc = c.unsqueeze(-3).expand_as(st)
            if cc.any():
                acc["l1_shear"][k] += (sp - st).abs()[cc].sum()
                acc["n_sh"][k] += cc.sum()
                a2, b2 = sp[cc].reshape(-1), st[cc].reshape(-1)
                if a2.std() > 1e-6 and b2.std() > 1e-6:
                    sh_num[k] += torch.corrcoef(torch.stack([a2, b2]))[0, 1]
                    sh_n[k] += 1
    model.train()
    n = acc["n"].clamp(min=1)
    l1c = (acc["l1_contact"] / n).cpu().numpy()
    base = (acc["base_contact"] / n).cpu().numpy()
    corr = (corr_num / corr_n.clamp(min=1)).cpu().numpy()
    l1sh = (acc["l1_shear"] / acc["n_sh"].clamp(min=1)).cpu().numpy()
    sh_corr = (sh_num / sh_n.clamp(min=1)).cpu().numpy()
    skill = 1.0 - l1c / np.maximum(base, 1e-9)
    return l1c, base, corr, skill, l1sh, sh_corr


@torch.no_grad()
def canvas_panel(model, loader, device, task_names, max_tasks: int = 8) -> np.ndarray:
    """One held-out window per task, rendered as prediction beside target.

    The scalar metrics say how close the canvases are; they do not say HOW a
    prediction is wrong. A blurred imprint, a silhouette in the wrong place and a
    correct shape at the wrong amplitude can all land on the same L1. This panel is
    the only artefact in the loop that distinguishes them, so it is logged every
    eval rather than assembled afterwards.
    """
    model.eval()
    seen, rows = {}, []
    for batch in loader:
        vis, cond, tgt, ti = [b.to(device) for b in batch[:4]]
        pred = per_gel(model.encode_composite({}, cond=cond, vis=vis))
        for b in range(len(ti)):
            k = int(ti[b])
            if k in seen or len(seen) >= max_tasks:
                continue
            # middle frame of the window, left gel
            f = pred.shape[1] // 2
            seen[k] = (pred[b, f, 0].float().cpu().numpy(),
                       tgt[b, f, 0].float().cpu().numpy())
        if len(seen) >= min(max_tasks, len(task_names)):
            break
    model.train()

    S, PAD, LBL = 112, 3, 118
    def cm(a, kind):
        u = (np.clip((a + 1) / 2, 0, 1) * 255).astype(np.uint8)
        c = cv2.applyColorMap(u, cv2.COLORMAP_INFERNO if kind == "d" else cv2.COLORMAP_JET)
        return cv2.resize(c, (S, S), interpolation=cv2.INTER_NEAREST)

    for k in sorted(seen):
        pr, gt = seen[k]
        cells = [cm(pr[0], "d"), cm(gt[0], "d"), cm(pr[1], "s"), cm(gt[1], "s"),
                 cm(pr[2], "s"), cm(gt[2], "s")]
        row = np.full((S + 8, LBL + len(cells) * (S + PAD), 3), 22, np.uint8)
        cv2.putText(row, task_names[k][:16], (5, S // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (235, 240, 248), 1, cv2.LINE_AA)
        for i, c in enumerate(cells):
            row[4:4 + S, LBL + i * (S + PAD):LBL + i * (S + PAD) + S] = c
        rows.append(row)
    if not rows:
        return np.zeros((10, 10, 3), np.uint8)

    W = rows[0].shape[1]
    hdr = np.full((30, W, 3), 14, np.uint8)
    for i, nm in enumerate(["pred d", "GT d", "pred sx", "GT sx", "pred sy", "GT sy"]):
        col = (90, 190, 255) if i % 2 == 0 else (235, 240, 248)
        cv2.putText(hdr, nm, (LBL + i * (S + PAD) + 2, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    return np.vstack([hdr] + rows)[:, :, ::-1]          # BGR -> RGB for wandb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="flexpi/data/univtac_lerobot")
    ap.add_argument("--out", default="flexpi/checkpoints/4dtac/univtac_renderer")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--holdout-per-task", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--code-dim", type=int, default=64)
    ap.add_argument("--vis-dropout", type=float, default=0.15)
    ap.add_argument("--cond-dropout", type=float, default=0.15)
    ap.add_argument("--vis-dir", default="moge_tac",
                    help="per-episode geometry-token cache directory inside each task root")
    ap.add_argument("--cond-keep", default="geom", help="comma list / ranges of cond dims to KEEP (rest masked inside the "
                    "renderer, mask saved with the weights). 'geom' = gel pose + sep, sep_min, sep-sep_min, sep_max.")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="4dtac")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--run-name", default="renderer")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    roots = sorted(p for p in Path(a.data_root).glob("univtac_*_lerobot")
                   if (p / a.vis_dir).is_dir() and (p / "pseudo_tactile_gt").is_dir())
    assert roots, f"no task roots with both {a.vis_dir}/ and pseudo_tactile_gt/"

    tr = WindowDataset(roots, a.holdout_per_task, "train", aux=False, vis_dir=a.vis_dir)
    va = WindowDataset(roots, a.holdout_per_task, "val", aux=False, vis_dir=a.vis_dir)
    _v = tr[0][0]                      # [T, V, P, C] -- derive the shape, do not assume
    VIS_V, VIS_P, VIS_D = int(_v.shape[1]), int(_v.shape[2]), int(_v.shape[3])
    print(f"vis cache '{a.vis_dir}': views={VIS_V} tokens={VIS_P} dim={VIS_D}")
    print(f"tasks={len(roots)}  train windows={len(tr)}  val windows={len(va)}")

    # Per-task mean canvas over TRAINING episodes only -- the baseline every number
    # is scored against, and a legitimate zero-input predictor.
    task_mean = []
    for ti, root in enumerate(roots):
        eps = [e for (r, e, _, t) in tr.items if t == ti][:30]
        m = np.mean([np.load(root / "pseudo_tactile_gt" / f"episode_{e:06d}.npy"
                             ).astype(np.float32).mean(0) for e in eps], axis=0)
        task_mean.append(torch.from_numpy(m))
    task_mean = torch.stack(task_mean)                       # [n_tasks,2,3,128,128]
    task_names = [r.name[8:-8] for r in roots]

    dl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, drop_last=True,
                    num_workers=a.num_workers, pin_memory=True, persistent_workers=True)
    dv = DataLoader(va, batch_size=a.batch_size, shuffle=False,
                    num_workers=max(2, a.num_workers // 2), pin_memory=True)

    dev = a.device
    keep = None
    if a.cond_keep == "geom":
        keep = list(range(14)) + [14 + 0, 14 + 2, 14 + 3, 14 + 4]
    elif a.cond_keep:
        keep = sorted({i for part in a.cond_keep.split(",") for i in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])})
    if keep is not None:
        print("cond_keep:", keep, flush=True)
    model = VisualTactileRenderer(cond_keep=keep, cond_dim=COND_DIM, code_dim=a.code_dim,
                                  vis_views=VIS_V, vis_tokens=VIS_P, vis_dim=VIS_D,
                                  vis_dropout=a.vis_dropout,
                                  cond_dropout=a.cond_dropout).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"renderer params: {n_par:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * (0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1.0)))
                                            * 0.99 + 0.01))
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project=a.wandb_project, name=a.wandb_name or a.run_name,
                         group="stage1_renderer", mode="online",
                         config={**vars(a), "params": n_par, "cond_dim": COND_DIM})

    best = float("inf"); hist = []
    it = iter(dl); model.train()
    for step in range(1, a.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        vis, cond, tgt, _ = [b.to(dev, non_blocking=True) for b in batch[:4]]
        pred = per_gel(model.encode_composite({}, cond=cond, vis=vis))
        loss, parts = losses(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].mul_(0.999).add_(v.float(), alpha=0.001)

        if step % 50 == 0:
            msg = " ".join(f"{k}={v.item():.4f}" for k, v in parts.items())
            print(f"step {step:6d} loss={loss.item():.4f} {msg} lr={sched.get_last_lr()[0]:.2e}",
                  flush=True)
            if run:
                run.log({"train/loss": loss.item(),
                         **{f"train/{k}": v.item() for k, v in parts.items()},
                         "lr": sched.get_last_lr()[0]}, step=step)

        if step % a.eval_every == 0 or step == a.steps:
            l1c, base, corr, skill, l1sh, sh_corr = evaluate(
                model, dv, dev, task_mean, len(roots))
            macro = float(np.mean(skill))
            print(f"  EVAL step {step}: macro skill {macro:+.4f} | "
                  f"l1_contact {l1c.mean():.4f} vs task-mean {base.mean():.4f} | "
                  f"corr {np.nanmean(corr):+.4f} | shear l1 {np.nanmean(l1sh):.4f} corr {np.nanmean(sh_corr):+.4f}", flush=True)
            for ti, root in enumerate(roots):
                print(f"    {root.name[8:-8]:22s} l1c {l1c[ti]:.4f} base {base[ti]:.4f} "
                      f"S {skill[ti]:+.3f} corr {corr[ti]:+.3f} "
                      f"sh {sh_corr[ti]:+.3f}", flush=True)
            hist.append({"step": step, "macro_skill": macro,
                         "l1_contact": float(l1c.mean()), "base": float(base.mean()),
                         "corr": float(np.nanmean(corr)),
                         "shear_l1": float(np.nanmean(l1sh)),
                         "shear_corr": float(np.nanmean(sh_corr)),
                         "per_task_skill": skill.tolist()})
            if run:
                import wandb as _wb
                panel = canvas_panel(model, dv, dev, task_names)
                run.log({"val/macro_skill": macro, "val/l1_contact": float(l1c.mean()),
                         "val/corr": float(np.nanmean(corr)),
                         "val/shear_l1": float(np.nanmean(l1sh)),
                         "val/shear_corr": float(np.nanmean(sh_corr)),
                         "val/canvas": _wb.Image(
                             panel, caption=f"step {step} - prediction vs target, "
                                            f"left gel, middle frame of the window"),
                         **{f"skill/{task_names[i]}": float(skill[i])
                            for i in range(len(task_names))}}, step=step)
            # Select on MACRO SKILL, which is what is reported. Selecting on raw
            # mean l1_contact instead quietly optimises for whichever tasks have
            # the most baseline headroom (lift_bottle's baseline is 0.337 against
            # grasp_classify's 0.114), so the two criteria do not agree.
            if -macro < best:
                best = -macro
                torch.save({"state_dict": model.state_dict(),
                            "encoder_kwargs": model.config_dict(),
                            "cond_layout": {"pose": [0, 14], "causal": [14, COND_DIM]},
                            "vis_spec": {"views": VIS_V, "tokens": VIS_P, "dim": VIS_D,
                                         "cache": a.vis_dir, "crop": 96}},
                           out / "renderer_best.pt")

    # Same payload as renderer_best.pt. The metadata is not decoration: stage 2's
    # loader compares `encoder_kwargs` and `cond_layout` before load_state_dict,
    # because two configs can share a parameter tree and still render different
    # canvases -- which strict=True cannot see. A final checkpoint missing them
    # would either fail that check or, worse, skip it.
    torch.save({"state_dict": model.state_dict(),
                "encoder_kwargs": model.config_dict(),
                "cond_layout": {"pose": [0, 14], "causal": [14, COND_DIM]},
                "vis_spec": {"views": VIS_V, "tokens": VIS_P, "dim": VIS_D,
                             "cache": a.vis_dir, "crop": 96}},
               out / "renderer_final.pt")
    (out / "stage1_metrics.json").write_text(json.dumps(
        {"params": n_par, "steps": a.steps, "batch_size": a.batch_size, "lr": a.lr,
         "cond_dim": COND_DIM, "code_dim": a.code_dim, "vis_dir": a.vis_dir,
         "vis_views": VIS_V, "vis_tokens": VIS_P, "vis_dim": VIS_D,
         "cond_keep": a.cond_keep,
         "episodes_train": len(tr), "episodes_val": len(va),
         "best_val_macro_skill": -best, "history": hist}, indent=1))
    print(f"\nbest held-out macro skill {-best:+.4f}; "
          f"final {hist[-1]['macro_skill']:+.4f}")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
