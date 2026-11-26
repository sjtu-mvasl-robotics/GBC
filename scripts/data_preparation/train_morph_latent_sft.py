"""SFT trainer for MotionLatentRetargeter on AMASS + GMR-G1 reference actions.

Drives the NEW morphology-conditioned model (the old train_graph_latent.py cannot).
Reuses the AMASSSequence10Dataset pipeline + SMPL/robot FK leaf helpers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MotionLatentRetargeter, masked_action_l2, latent_smoothness_loss,
)
from GBC.utils.data_preparation.motion_canonicalize import canonicalize_motion, CANONICAL_FPS
from GBC.utils.data_preparation.g1_sft_helpers import (
    build_g1_robot_batch, make_g1_fk_bundle, g1_fk_link_loss,
)
from GBC_MUJICA.data_preparation.gbc_retargeting.amass_sequence10_dataset import (
    build_sequence10_datasets,
)
from GBC_MUJICA.data_preparation.gbc_retargeting.train_sequence_retargeter import (
    make_loader, load_fit, make_root_features,
)


def batch_to_model_inputs(batch, fit, device):
    poses = batch["poses"].to(device)
    trans = batch["trans"].to(device)
    poses, trans = canonicalize_motion(poses, trans)             # P4
    b = poses.shape[0]
    pose_aa = poses[..., 3:66].reshape(b, poses.shape[1], 21, 3)
    root_pose = make_root_features(poses, trans)                 # (B,T,9)
    beta = fit["beta"].to(device).expand(b, -1)
    ref = batch["reference_actions"].to(device)
    return pose_aa, root_pose, beta, ref, poses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="GBC_MUJICA/GBC_MUJICA/data_preparation/humanoid_cfg/unitree_g1.yaml")
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--reference-actions-dir", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--z-dim", type=int, default=256)
    ap.add_argument("--action-weight", type=float, default=1000.0)
    ap.add_argument("--fk-weight", type=float, default=1.0)
    ap.add_argument("--smooth-weight", type=float, default=1e-3)
    ap.add_argument("--mfme-ckpt", default=None, help="pretrained MFME state_dict (Plan 3)")
    ap.add_argument("--freeze-mfme", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps", type=int, default=0, help="0=full epochs")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = yaml.safe_load(open(args.cfg))

    train_ds, val_ds, _ = build_sequence10_datasets(
        dataset_path=args.dataset_path, window=args.window, stride=args.stride,
        val_ratio=0.1, seed=0, target_fps=CANONICAL_FPS,
        reference_actions_dir=args.reference_actions_dir, require_reference_actions=True,
    )
    loader = make_loader(train_ds, args, shuffle=True)
    fit = load_fit(cfg["base"]["smpl_fits_dir"], device)
    rb, _ = build_g1_robot_batch(args.cfg, device, args.batch_size)
    fk_bundle = make_g1_fk_bundle(args.cfg, device) if args.fk_weight > 0 else None

    model = MotionLatentRetargeter(d_model=args.d_model, z_dim=args.z_dim).to(device)
    if args.mfme_ckpt:
        state = torch.load(args.mfme_ckpt, map_location=device)
        missing, unexpected = model.mfme.load_state_dict(state, strict=False)
        print(f"loaded MFME ckpt: missing={list(missing)} unexpected={list(unexpected)}")
    if args.freeze_mfme:
        for p in model.mfme.parameters():
            p.requires_grad_(False)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)

    step, t0 = 0, time.time()
    log = []
    for epoch in range(args.epochs):
        for batch in loader:
            bs = batch["poses"].shape[0]
            rb_b = rb if bs == args.batch_size else build_g1_robot_batch(args.cfg, device, bs)[0]
            pose_aa, root_pose, beta, ref, poses_canon = batch_to_model_inputs(batch, fit, device)
            out = model(pose_aa=pose_aa, root_pose=root_pose, robot_batch=rb_b, beta=beta, sample=False)
            recon = masked_action_l2(out["actions"], ref, rb_b.get("dof_padding_mask"))
            fk = (g1_fk_link_loss(fk_bundle, out["actions"], poses_canon, fit, device)
                  if fk_bundle is not None else out["actions"].new_zeros(()))
            smooth = latent_smoothness_loss(out["z"])
            loss = args.action_weight * recon + args.fk_weight * fk + args.smooth_weight * smooth
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 50 == 0:
                rec = {"step": step, "epoch": epoch, "loss": float(loss.item()),
                       "recon": float(recon.item()), "fk": float(fk.item()),
                       "smooth": float(smooth.item()), "elapsed_sec": time.time() - t0}
                log.append(rec); print(json.dumps(rec))
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    torch.save({"model": model.state_dict(), "args": vars(args)}, save_dir / "last.pt")
    (save_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"saved {save_dir/'last.pt'}")


if __name__ == "__main__":
    main()
