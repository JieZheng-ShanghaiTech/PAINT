"""Train PAINT on one perturbation screen.

    python -m paint.train --dataset norman --out runs/norman_s42 --seed 42
    python -m paint.train --dataset norman --pretrained-encoder --out runs/norman_pre_s42 --seed 42

By default the pathway encoder is randomly initialized and trained end-to-end; passing
--pretrained-encoder (or --encoder-ckpt) loads and freezes a pretrained encoder checkpoint.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .config import LossConfig, Paths, TrainConfig, get_dataset
from .eval import compute_train_center, score_population
from .model import build_paint, gene_to_canvas, population_loss
from .prepare import build_dataset, collate_batch
from .utils import build_banks, cap_threads, count_params, encode_cells, log, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _default_forward(model, batch, z0, device):
    """One prediction step: footprint -> transport -> decoder -> (delta, z1)."""
    c = model.footprint(
        batch["gene_slot_tensor"].to(device), batch["gene_slot_mask"].to(device))
    z1 = model.transport(z0, c)
    delta = model.decoder(z1, c, batch["control_mean_gene"].to(device))
    return delta, z1


def _default_loss_fn(pred_delta, batch, device, cfg):
    """The population objective on the batch's targets -> (loss, parts)."""
    return population_loss(pred_delta, batch["target_delta_gene"].to(device), cfg)


def _resolve_encoder_ckpt(paths: Paths, args) -> Path | None:
    enc_ckpt = getattr(args, "encoder_ckpt", None)
    if enc_ckpt:
        return Path(enc_ckpt)
    if getattr(args, "pretrained_encoder", False) or getattr(args, "from_scratch", True) is False:
        return paths.encoder_ckpt
    return None


def _is_scratch(args) -> bool:
    return not (
        bool(getattr(args, "encoder_ckpt", None))
        or bool(getattr(args, "pretrained_encoder", False))
        or (getattr(args, "from_scratch", True) is False)
    )


def default_model(paths, args, n_genes: int):
    enc_ckpt = _resolve_encoder_ckpt(paths, args)
    scratch = enc_ckpt is None
    dropout = args.dropout if args.dropout is not None else (TrainConfig.dropout if scratch else 0.1)
    grad_ckpt = bool(getattr(args, "grad_ckpt", TrainConfig.grad_ckpt)) if scratch else False
    return build_paint(
        encoder_ckpt=enc_ckpt,
        mask_dir=paths.masks,
        n_genes=n_genes,
        d_z=args.d_z,
        transport_depth=args.transport_depth,
        dropout=dropout,
        freeze_encoder=not scratch,
        grad_ckpt=grad_ckpt,
    )


def train(
    args,
    *,
    model_fn=default_model,
    dataset_hook=None,
    forward_fn=_default_forward,
    loss_fn=_default_loss_fn,
    score_fn=score_population,
    loss_cfg: LossConfig | None = None,
    genept_lookup=None,
) -> dict:
    """Train and select best checkpoint on validation; seams support extras/ablations.py."""
    scratch = _is_scratch(args)
    if getattr(args, "wd", None) is None:
        args.wd = TrainConfig.wd if scratch else 0.05
    if getattr(args, "dropout", None) is None:
        args.dropout = TrainConfig.dropout if scratch else 0.1
    if getattr(args, "batch_size", None) is None:
        args.batch_size = TrainConfig.batch_size if scratch else 8

    set_seed(args.seed)
    paths = Paths.resolve()
    spec = get_dataset(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("w") as fh:
        json.dump(vars(args), fh, indent=2)

    strategy = None if getattr(args, "setting", "ood") == "ood" else "cell_holdout"
    SPLIT_SEED = 42
    train_ds = build_dataset(paths, spec, "train", strategy=strategy, seed=SPLIT_SEED, genept_lookup=genept_lookup)
    val_ds = build_dataset(paths, spec, "val", strategy=strategy, seed=SPLIT_SEED, genept_lookup=genept_lookup)
    if dataset_hook is not None:
        dataset_hook(train_ds, "train")
        dataset_hook(val_ds, "val")
    train_center = compute_train_center(train_ds).to(DEVICE)
    n_genes = int(train_ds.n_genes)
    log(f"{args.dataset}: {len(train_ds.records)} train / {len(val_ds.records)} val conditions, {n_genes} genes")
    if len(val_ds.records) == 0:
        raise RuntimeError(
            f"{args.dataset} has an empty validation split; checkpoint selection needs one. "
            "Check split_strategy in paint/config.py."
        )

    model = model_fn(paths, args, n_genes).to(DEVICE)
    model.eval()

    train_encoder = any(p.requires_grad for p in model.encoder.parameters())
    if train_encoder and not scratch:
        raise RuntimeError(
            "train.py precomputes bottlenecks when using a frozen pretrained encoder; omit --pretrained-encoder/--encoder-ckpt for end-to-end training."
        )

    if DEVICE.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if train_encoder:
        bank_s = 0.0
        cpix = train_ds.canvas_pixel_indices.to(DEVICE)
        cgene = train_ds.canvas_gene_indices.to(DEVICE)
        ctrl_pool = train_ds._sample_cells(train_ds.records[0]["control_indices"], args.control_bank, salt=778).to(DEVICE)
        ctrl_eval = train_ds._sample_cells(train_ds.records[0]["control_indices"], args.control_bank, salt=777).to(DEVICE)
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        params = head_params + enc_params
        enc_lr = float(getattr(args, "enc_lr", TrainConfig.enc_lr))
        opt = AdamW([{"params": head_params, "lr": args.lr}, {"params": enc_params, "lr": enc_lr}], weight_decay=args.wd)
        log(f"trainable: encoder={count_params(enc_params):.1f}M + head={count_params(head_params):.1f}M (end-to-end random init)")
    else:
        t_bank = time.perf_counter()
        control_bank, z1_target, name_to_idx = build_banks(
            model, train_ds, device=DEVICE, n_control=args.control_bank, n_perturb=args.z1_cells
        )
        bank_s = time.perf_counter() - t_bank
        z0_eval = control_bank[: args.z0_pool].mean(0, keepdim=True)
        params = model.trainable_parameters()
        opt = AdamW(params, lr=args.lr, weight_decay=args.wd)
        log(f"trainable: {count_params(params):.1f}M (footprint + transport + decoder); encoder frozen")

    model.train()
    loss_cfg = loss_cfg or LossConfig()
    sched = SequentialLR(
        opt,
        [LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=args.warmup),
         CosineAnnealingLR(opt, T_max=max(args.max_steps - args.warmup, 1), eta_min=1e-7)],
        milestones=[args.warmup],
    )
    scaler = GradScaler(enabled=DEVICE.startswith("cuda"))
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_batch, drop_last=True, persistent_workers=args.num_workers > 0,
    )

    best, step, history = -1e9, 0, []
    t_train = time.perf_counter()
    ctrl_batch = int(getattr(args, "ctrl_batch", TrainConfig.ctrl_batch))
    while step < args.max_steps:
        for batch in loader:
            b = len(batch["condition_name"])
            if train_encoder:
                sel = torch.randint(0, ctrl_pool.shape[0], (ctrl_batch,), device=DEVICE)
                canvas = gene_to_canvas(ctrl_pool.index_select(0, sel), cpix, cgene)
                with autocast("cuda", enabled=DEVICE.startswith("cuda")):
                    z0 = model.encode(canvas).float().mean(0, keepdim=True).expand(b, -1, -1)
                    delta, _ = forward_fn(model, batch, z0, DEVICE)
                    l_pop, parts = loss_fn(delta, batch, DEVICE, loss_cfg)
                    l_lat = l_pop.new_zeros(())
                    loss = l_pop
            else:
                idxs = torch.tensor([name_to_idx[str(n)] for n in batch["condition_name"]], device=DEVICE)
                sel = torch.randperm(control_bank.shape[0], device=DEVICE)[: args.z0_pool]
                z0 = control_bank.index_select(0, sel).mean(0, keepdim=True).expand(b, -1, -1)
                with autocast("cuda", enabled=DEVICE.startswith("cuda")):
                    delta, z1 = forward_fn(model, batch, z0, DEVICE)
                    l_pop, parts = loss_fn(delta, batch, DEVICE, loss_cfg)
                    l_lat = F.mse_loss(z1.float(), z1_target.index_select(0, idxs).float())
                    loss = l_pop + args.lambda_latent * l_lat

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            if step % 50 == 0:
                log(f"step {step}/{args.max_steps} loss={float(loss.detach()):.3f} "
                    f"pop={float(l_pop.detach()):.3f} latent={float(l_lat.detach()):.4f} "
                    f"pcc_top={float(parts['pcc_top300']):.3f}")

            if step % args.eval_every == 0 or step >= args.max_steps:
                if train_encoder:
                    model.eval()
                    z0_eval = encode_cells(
                        model, ctrl_eval[: args.z0_pool], cpix, cgene, device=DEVICE
                    ).mean(0, keepdim=True)
                metrics = score_fn(model, val_ds, z0_eval, device=DEVICE, center=train_center)
                model.train()
                comp = metrics.get("pcc300", 0.0) + metrics.get("ovl20", 0.0)
                tag = ""
                if comp > best:
                    best = comp
                    torch.save({"step": step, "model": model.state_dict(), "val_metrics": metrics, "args": vars(args)}, out / "best.pt")
                    tag = "  [BEST]"
                history.append({"step": step, "val": metrics})
                log(f">>> step {step} VAL {metrics}{tag}")
                with (out / "history.json").open("w") as fh:
                    json.dump(history, fh, indent=2)

            if step >= args.max_steps:
                break

    train_s = time.perf_counter() - t_train
    torch.save({"step": step, "model": model.state_dict(), "args": vars(args)}, out / "final.pt")

    timing = {
        "method": "PAINT", "dataset": args.dataset, "setting": getattr(args, "setting", "ood"),
        "trainable_params_M": round(count_params(params), 3),
        "banking_s": round(bank_s, 2), "train_s": round(train_s, 2),
        "total_s": round(bank_s + train_s, 2), "steps": step,
        "sec_per_step": round(train_s / max(step, 1), 4),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE.startswith("cuda") else None,
        "device": DEVICE,
    }
    with (out / "timing.json").open("w") as fh:
        json.dump(timing, fh, indent=2)
    log(f"TIMING PAINT {args.dataset}/{timing['setting']}: banking={bank_s:.1f}s "
        f"train={train_s:.1f}s total={timing['total_s']:.1f}s "
        f"params={timing['trainable_params_M']:.1f}M peak_mem={timing['peak_mem_gb']}GB")
    log(f"done. best val composite={best:.4f}. score on test with:  python -m paint.eval --dataset {args.dataset} --ckpt {out}/best.pt")
    return {"best_val_composite": best, "history": history, "timing": timing}


def main() -> None:
    cap_threads()
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="norman",
                   choices=["norman", "adamson", "replogle_k562ess", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat"])
    p.add_argument("--setting", default="ood", choices=["ood", "nonood"],
                   help="ood = unseen-perturbation split; nonood = seen-perturbation cell-holdout")
    p.add_argument("--out", required=True, help="run directory for checkpoints and logs")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--pretrained-encoder", action="store_true", default=False,
                   help="load and freeze $PAINT_ROOT/checkpoints/encoder.pt instead of training from scratch")
    p.add_argument("--encoder-ckpt", type=str, default=None,
                   help="optional pretrained encoder checkpoint path (freezes encoder)")
    p.add_argument("--from-scratch", action="store_true", default=True,
                   help="train encoder end-to-end from random initialization (default)")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--enc-lr", type=float, default=d.enc_lr, help="encoder learning rate for end-to-end training")
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=d.max_steps)
    p.add_argument("--warmup", type=int, default=d.warmup)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--ctrl-batch", type=int, default=d.ctrl_batch, help="control cells encoded per step during end-to-end training")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=d.grad_ckpt,
                   help="activation checkpointing for encoder forward pass (default: enabled)")
    p.add_argument("--transport-depth", type=int, default=d.transport_depth)
    p.add_argument("--d-z", type=int, default=d.d_z)
    p.add_argument("--lambda-latent", type=float, default=d.lambda_latent)
    p.add_argument("--control-bank", type=int, default=d.control_bank)
    p.add_argument("--z0-pool", type=int, default=d.z0_pool)
    p.add_argument("--z1-cells", type=int, default=d.z1_cells)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    train(p.parse_args())


if __name__ == "__main__":
    main()


__all__ = ["default_model", "train"]
