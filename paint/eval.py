"""Score a trained PAINT checkpoint on the test split.

    python -m paint.eval --dataset norman --ckpt runs/norman_s42/best.pt

Two readouts, both from the same deterministic transport:
  population    apply transport to the mean control bottleneck -> one Delta per condition
  distribution  apply transport to each control cell bottleneck -> per-cell distribution
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from .config import Paths, get_dataset
from .model import build_paint
from .prepare import build_dataset, collate_batch
from .utils import (
    build_reference_metadata,
    cap_threads,
    distribution_metrics,
    encode_cells,
    fast_population_metrics,
    log,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compute_train_center(train_ds, gene_names: Sequence[str] | None = None) -> torch.Tensor:
    """Gene-wise mean target delta across training perturbations (Eq. 2)."""
    center = torch.stack([p["target_delta_gene"].float() for p in train_ds.payloads], dim=0).mean(0)
    if gene_names is not None:
        idx = {str(g): i for i, g in enumerate(train_ds.gene_names)}
        cols = torch.tensor([idx[str(g)] for g in gene_names], dtype=torch.long)
        center = center[cols]
    return center


@torch.no_grad()
def eval_control_bottleneck(
    model,
    train_ds,
    *,
    device: str = DEVICE,
    control_bank: int = 512,
    z0_pool: int = 64,
) -> torch.Tensor:
    """Encode training control cells once and return the pooled bottleneck z0 [1, T, D]."""
    ctrl = train_ds._sample_cells(train_ds.records[0]["control_indices"], control_bank, salt=777)
    bank = encode_cells(
        model,
        ctrl,
        train_ds.canvas_pixel_indices.to(device),
        train_ds.canvas_gene_indices.to(device),
        device=device,
    )
    return bank[:z0_pool].mean(0, keepdim=True)


def _align_indices(pred_genes, pred_conds, reference):
    rgn = [str(g) for g in reference["gene_names"]]
    rcn = [str(c) for c in reference["condition_names"]]
    pgi = {str(g): i for i, g in enumerate(pred_genes)}
    gcols = torch.tensor([pgi[g] for g in rgn], dtype=torch.long)
    pci = {str(c): i for i, c in enumerate(pred_conds)}
    keep = [i for i, c in enumerate(rcn) if c in pci]
    rows = torch.tensor([pci[rcn[i]] for i in keep], dtype=torch.long)
    return gcols, keep, rows, [rcn[i] for i in keep]


def _align_to_reference(pred, pred_genes, pred_conds, reference):
    """Reorder prediction [C_pred, G_pred] to match reference genes and conditions."""
    gcols, keep, rows, _ = _align_indices(pred_genes, pred_conds, reference)
    pg = pred[:, gcols]
    target = reference["target_delta"].float()[keep]
    deg = reference["deg_mask"].bool()[keep]
    return pg[rows], target, deg


def score_against_reference(
    delta: torch.Tensor,
    pred_genes: Sequence[str],
    pred_conds: Sequence[str],
    train_ds,
    reference: dict,
    *,
    device: str = DEVICE,
) -> dict:
    """Align predictions to a reference and score with the Eq. 2 training center."""
    pred_aligned, target, deg_mask = _align_to_reference(delta, pred_genes, pred_conds, reference)
    center = compute_train_center(train_ds, reference["gene_names"])
    return fast_population_metrics(
        pred_aligned.to(device),
        target.to(device),
        deg_mask.to(device),
        center=center.to(device),
    )


@torch.no_grad()
def predict_population(model, dataset, z0, *, device: str = DEVICE):
    """-> (delta [n_conditions, G], names, truth)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_batch)
    preds, names = [], []
    tgt, ctrl, topdeg, degm = [], [], [], []
    for batch in loader:
        b = len(batch["condition_name"])
        with autocast("cuda", enabled=device.startswith("cuda")):
            out = model(
                z0=z0.expand(b, -1, -1),
                gene_slot_tensor=batch["gene_slot_tensor"].to(device),
                gene_slot_mask=batch["gene_slot_mask"].to(device),
                control_mean_gene=batch["control_mean_gene"].to(device),
            )
        preds.append(out["delta"].float().cpu())
        names += [str(n) for n in batch["condition_name"]]
        tgt.append(batch["target_delta_gene"].float())
        ctrl.append(batch["control_mean_gene"].float())
        topdeg.append(batch["top_deg_mask_gene"])
        degm.append(batch["deg_mask_gene"])
    truth = {
        "target_delta": torch.cat(tgt, 0),
        "control_mean": torch.cat(ctrl, 0),
        "top_deg_mask": torch.cat(topdeg, 0),
        "deg_mask": torch.cat(degm, 0),
    }
    return torch.cat(preds, 0), names, truth


def score_population(
    model,
    dataset,
    z0,
    *,
    device: str = DEVICE,
    center: torch.Tensor | None = None,
) -> dict:
    """Predict on `dataset` and score against its own targets."""
    delta, _, truth = predict_population(model, dataset, z0, device=device)
    m = fast_population_metrics(
        delta.to(device),
        truth["target_delta"].to(device),
        truth["deg_mask"].to(device),
        center=None if center is None else center.to(device),
    )
    model.train()
    return m


@torch.no_grad()
def predict_distribution(model, dataset, control_cells, *, device: str, n_cells: int = 64):
    """Per-cell responses: transport each control cell's own bottleneck."""
    model.eval()
    cpix = dataset.canvas_pixel_indices.to(device)
    cgene = dataset.canvas_gene_indices.to(device)
    z0_cells = encode_cells(model, control_cells[:n_cells], cpix, cgene, device=device)
    cell_expr = control_cells[:n_cells].float().cpu()

    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_batch)
    preds, names = [], []
    for batch in loader:
        b = len(batch["condition_name"])
        z0 = z0_cells.unsqueeze(0).expand(b, -1, -1, -1).reshape(b * n_cells, *z0_cells.shape[1:])
        rep = lambda t: t.to(device).repeat_interleave(n_cells, 0)  # noqa: E731
        with autocast("cuda", enabled=device.startswith("cuda")):
            out = model(
                z0=z0,
                gene_slot_tensor=rep(batch["gene_slot_tensor"]),
                gene_slot_mask=rep(batch["gene_slot_mask"]),
                control_mean_gene=rep(batch["control_mean_gene"]),
            )
        d = out["delta"].float().reshape(b, n_cells, -1).cpu()
        preds.append(cell_expr.unsqueeze(0) + d)
        names += [str(n) for n in batch["condition_name"]]
    return torch.cat(preds, 0), names


def main() -> None:
    cap_threads()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="norman",
                   choices=["norman", "adamson", "replogle_k562ess", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat"])
    p.add_argument("--setting", default="auto", choices=["auto", "ood", "nonood"],
                   help="split setting (default: inferred from checkpoint)")
    p.add_argument("--ckpt", required=True, help="checkpoint to score")
    p.add_argument("--reference", type=Path, default=None, help="optional reference .pt override")
    p.add_argument("--distribution", action="store_true",
                   help="also score the per-cell distribution")
    p.add_argument("--out", default=None, help="write metrics json here")
    p.add_argument("--control-bank", type=int, default=512)
    p.add_argument("--z0-pool", type=int, default=64)
    args = p.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved = blob.get("args", {})
    ckpt_setting = saved.get("setting", "ood")
    if args.setting == "auto":
        setting = ckpt_setting
    elif "setting" in saved and args.setting != ckpt_setting:
        raise ValueError(f"--setting {args.setting!r} disagrees with checkpoint setting {ckpt_setting!r}")
    else:
        setting = args.setting
    strategy = None if setting == "ood" else "cell_holdout"

    paths = Paths.resolve()
    spec = get_dataset(args.dataset)
    train_ds = build_dataset(paths, spec, "train", strategy=strategy, seed=42)
    test_ds = build_dataset(
        paths, spec, "test", strategy=strategy, seed=42,
        benchmark_cells=args.z0_pool if (args.distribution and setting == "nonood") else 0,
    )

    model = build_paint(
        encoder_ckpt=None, mask_dir=paths.masks, n_genes=int(train_ds.n_genes),
        d_z=saved.get("d_z", 768), transport_depth=saved.get("transport_depth", 2), dropout=0.0,
    ).to(DEVICE)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()

    if args.distribution:
        ctrl = train_ds._sample_cells(train_ds.records[0]["control_indices"], args.control_bank, salt=777)
        z0 = encode_cells(
            model, ctrl, train_ds.canvas_pixel_indices.to(DEVICE), train_ds.canvas_gene_indices.to(DEVICE), device=DEVICE
        )[: args.z0_pool].mean(0, keepdim=True)
    else:
        z0 = eval_control_bottleneck(model, train_ds, device=DEVICE, control_bank=args.control_bank, z0_pool=args.z0_pool)

    delta, ref_names, truth = predict_population(model, test_ds, z0, device=DEVICE)
    log(f"scored {args.ckpt} ({delta.shape[0]} conditions, setting={setting})")

    if args.reference is not None:
        ref_path = args.reference
    elif setting == "ood":
        ref_path = paths.reference(spec.reference_key)
    else:
        cand = paths.references / f"{spec.reference_key}_nonood_test_reference.pt"
        ref_path = cand if cand.exists() else None

    if ref_path is not None:
        reference = torch.load(ref_path, map_location="cpu", weights_only=False)
        metrics = score_against_reference(delta, test_ds.gene_names, ref_names, train_ds, reference, device=DEVICE)
        gcols, keep, rows, aligned_names = _align_indices(test_ds.gene_names, ref_names, reference)
        if args.distribution:
            cell_pred, dnames = predict_distribution(model, test_ds, ctrl, device=DEVICE, n_cells=args.z0_pool)
            d_map = {n: i for i, n in enumerate(dnames)}
            c_rows = torch.tensor([d_map[n] for n in aligned_names], dtype=torch.long)
            pred_cells_ref = cell_pred[c_rows][:, :, gcols]
            true_cells_ref = reference.get("true_cells")
            if true_cells_ref is not None:
                true_cells_aligned = [true_cells_ref[i] for i in keep]
            else:
                p_idx = [test_ds.records.index(r) for r in test_ds.records]
                t_map = {str(test_ds.records[i]["condition_name"]): i for i in p_idx}
                true_cells_aligned = [test_ds[t_map[n]]["perturbed_gene_cells"][:, gcols] for n in aligned_names]
            ctrl_ref = reference.get("control_mean")
            ctrl_aligned = ctrl_ref[keep] if isinstance(ctrl_ref, torch.Tensor) else truth["control_mean"][rows][:, gcols]
            metrics.update(distribution_metrics(
                delta[rows][:, gcols], pred_cells_ref, true_cells_aligned, ctrl_aligned, aligned_names
            ))
        metadata = build_reference_metadata(
            delta[rows][:, gcols], reference, dataset_name=test_ds.dataset_name,
            include_distribution=args.distribution, has_pred_cells=args.distribution,
        )
        log(f"setting={setting} reference_hash={metadata['reference_hash']}")
    else:
        center = compute_train_center(train_ds)
        metrics = fast_population_metrics(
            delta.to(DEVICE), truth["target_delta"].to(DEVICE), truth["deg_mask"].to(DEVICE),
            center=center.to(DEVICE),
        )
        if args.distribution:
            cell_pred, dnames = predict_distribution(model, test_ds, ctrl, device=DEVICE, n_cells=args.z0_pool)
            d_map = {n: i for i, n in enumerate(dnames)}
            pred_cells = cell_pred[[d_map[n] for n in ref_names]]
            true_cells = [test_ds[i]["perturbed_gene_cells"] for i in range(len(test_ds))]
            metrics.update(distribution_metrics(delta, pred_cells, true_cells, truth["control_mean"], ref_names))
        metadata = {
            "dataset_name": test_ds.dataset_name, "method": "paint", "split": "test",
            "setting": setting, "n_conditions": int(delta.shape[0]),
        }
        log(f"setting={setting} (scored on held-out test split)")

    print(json.dumps(metrics, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            json.dump({"metrics": metrics, "metadata": metadata}, fh, indent=2)


if __name__ == "__main__":
    main()


__all__ = [
    "compute_train_center",
    "eval_control_bottleneck",
    "_align_to_reference",
    "score_against_reference",
    "predict_population",
    "score_population",
    "predict_distribution",
]
