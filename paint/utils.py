"""Runtime utilities, encoder bottleneck banking, and population/distribution metrics."""
from __future__ import annotations

import hashlib
import random
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.amp import autocast

from .config import N_PATCHES, PATCH_DIM
from .model import gene_to_canvas


def cap_threads(n: int = 8) -> None:
    """Cap PyTorch intra-op CPU threads to avoid over-subscribing large hosts."""
    torch.set_num_threads(int(n))


def log(msg: str) -> None:
    """Timestamped stdout logger."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(params: Iterable[torch.nn.Parameter]) -> float:
    """Total parameter count in millions."""
    return sum(p.numel() for p in params) / 1e6


@torch.no_grad()
def encode_cells(
    model,
    cells: torch.Tensor,
    canvas_pixel_indices: torch.Tensor,
    canvas_gene_indices: torch.Tensor,
    *,
    device: str,
    chunk: int = 128,
) -> torch.Tensor:
    """Encode cell expression vectors [N, G] -> pathway bottlenecks [N, T, D]."""
    out = []
    for s in range(0, cells.shape[0], chunk):
        canvas = gene_to_canvas(
            cells[s:s + chunk].to(device), canvas_pixel_indices, canvas_gene_indices
        ).view(-1, N_PATCHES, PATCH_DIM)
        with autocast("cuda", enabled=device.startswith("cuda")):
            out.append(model.encode(canvas).float())
    return torch.cat(out, 0)


@torch.no_grad()
def build_banks(model, dataset, *, device: str, n_control: int, n_perturb: int):
    """Precompute frozen-encoder control_bank, per-condition z1_mean, and name index."""
    cpix = dataset.canvas_pixel_indices.to(device)
    cgene = dataset.canvas_gene_indices.to(device)

    ctrl_idx = dataset.records[0]["control_indices"]
    ctrl_cells = dataset._sample_cells(ctrl_idx, n_control, salt=777)
    control_bank = encode_cells(model, ctrl_cells, cpix, cgene, device=device)

    z1_list, name_to_idx = [], {}
    t0 = time.time()
    for i, rec in enumerate(dataset.records):
        cells = dataset._sample_cells(rec["perturb_indices"], n_perturb, salt=900 + i)
        z1_list.append(encode_cells(model, cells, cpix, cgene, device=device).mean(0))
        name_to_idx[str(rec["condition_name"])] = i
    z1_mean = torch.stack(z1_list).to(device)

    log(f"banks: control {tuple(control_bank.shape)} z1 {tuple(z1_mean.shape)} "
        f"in {time.time() - t0:.1f}s")
    return control_bank, z1_mean, name_to_idx


# --------------------------------------------------------------------------- #
# Vectorized population metrics
# --------------------------------------------------------------------------- #

def _topk_mask(x: torch.Tensor, k: int) -> torch.Tensor:
    """[C, G] -> bool mask of the k largest-|value| genes per condition."""
    k = min(max(int(k), 1), x.shape[1])
    idx = torch.topk(x.abs(), k=k, dim=1).indices
    return torch.zeros_like(x, dtype=torch.bool).scatter_(1, idx, True)


def _masked_pearson(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    """Per-condition Pearson over masked genes (<3 genes or zero variance -> dropped)."""
    m = mask.float()
    n = m.sum(1)
    pm = (pred * m).sum(1) / n.clamp_min(1)
    tm = (target * m).sum(1) / n.clamp_min(1)
    pc = (pred - pm.unsqueeze(1)) * m
    tc = (target - tm.unsqueeze(1)) * m
    num = (pc * tc).sum(1)
    den = pc.norm(dim=1) * tc.norm(dim=1)
    valid = (n >= 3) & (den > 0)
    if not bool(valid.any()):
        return float("nan")
    return float((num[valid] / den[valid]).mean())


def _direction(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    """Per-condition sign agreement over masked non-zero targets, macro-averaged."""
    mm = mask & (target.abs() > 0)
    n = mm.sum(1)
    agree = (torch.sign(pred) == torch.sign(target)).float()
    s = (agree * mm.float()).sum(1)
    valid = n >= 1
    if not bool(valid.any()):
        return float("nan")
    return float((s[valid] / n[valid]).mean())


def _ovl_topk(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    """Overlap fraction between top-k |pred| and top-k |target| genes, macro-averaged."""
    k = min(max(int(k), 1), pred.shape[1])
    pi = torch.topk(pred.abs(), k, dim=1).indices
    ti = torch.topk(target.abs(), k, dim=1).indices
    hit = torch.zeros_like(pred, dtype=torch.bool).scatter(1, ti, True)
    return float(hit.gather(1, pi).float().sum(1).div(k).mean())


def _ovl_deg(pred: torch.Tensor, deg_mask: torch.Tensor) -> float:
    """Overlap of top-|DEG| predicted genes with each condition's DEG set."""
    n = deg_mask.sum(1)
    order = pred.abs().argsort(dim=1, descending=True)
    rank = torch.empty_like(order)
    ar = torch.arange(pred.shape[1], device=pred.device).unsqueeze(0).expand_as(order)
    rank.scatter_(1, order, ar)
    in_topn = rank < n.clamp_min(1).unsqueeze(1)
    ov = (in_topn & deg_mask).sum(1).float() / n.clamp_min(1).float()
    valid = n >= 1
    if not bool(valid.any()):
        return float("nan")
    return float(ov[valid].mean())


@torch.no_grad()
def fast_population_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    deg_mask: torch.Tensor | None = None,
    *,
    center: torch.Tensor | None = None,
) -> dict:
    """Compute paper population metrics from [C, G] predicted and target deltas."""
    pred = pred.float()
    target = target.float()
    full = torch.ones_like(pred, dtype=torch.bool)
    top20, top50, top300 = _topk_mask(target, 20), _topk_mask(target, 50), _topk_mask(target, 300)

    dbar = (
        target.mean(0, keepdim=True)
        if center is None
        else center.float().to(target.device).view(1, -1)
    )
    rp, rt = pred - dbar, target - dbar

    out = {
        "pcc20": _masked_pearson(pred, target, top20),
        "pcc50": _masked_pearson(pred, target, top50),
        "pcc300": _masked_pearson(pred, target, top300),
        "pcc_all": _masked_pearson(pred, target, full),
        "dir20": _direction(pred, target, top20),
        "dir50": _direction(pred, target, top50),
        "dir300": _direction(pred, target, top300),
        "resid300": _masked_pearson(rp, rt, top300),
        "ovl20": _ovl_topk(pred, target, 20),
        "ovl50": _ovl_topk(pred, target, 50),
        "mae": float((pred - target).abs().mean(1).mean()),
    }
    if deg_mask is not None:
        deg = deg_mask.bool()
        out.update({
            "pcc_deg": _masked_pearson(pred, target, deg),
            "dir_deg": _direction(pred, target, deg),
            "resid_deg": _masked_pearson(rp, rt, deg),
            "ovl_deg": _ovl_deg(pred, deg),
        })
    return {k: round(v, 4) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Distribution metrics & reference hashing
# --------------------------------------------------------------------------- #

def compute_energy_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    """Euclidean energy distance 2*E||X-Y|| - E||X-X'|| - E||Y-Y'||."""
    x, y = x.detach().float(), y.detach().float()
    return float((2 * torch.cdist(x, y).mean() - torch.cdist(x, x).mean() - torch.cdist(y, y).mean()).item())


def top5_knn_accuracy(
    pred_cells: torch.Tensor,
    true_cells: torch.Tensor,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    k: int = 5,
    max_neighbors: int = 2048,
) -> float:
    """Top-k unique condition-label recall over cosine nearest predicted vectors."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import LabelEncoder

    if len(pred_cells) == 0 or len(true_cells) == 0:
        return 0.0
    le = LabelEncoder()
    le.fit(np.concatenate([pred_labels, true_labels]))
    pred_enc = le.transform(pred_labels)
    true_enc = le.transform(true_labels)
    pred_np = pred_cells.detach().float().cpu().numpy()
    true_np = true_cells.detach().float().cpu().numpy()

    n_neighbors = min(len(pred_np), max(int(k), int(max_neighbors)))
    _, indices = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine").fit(pred_np).kneighbors(true_np)

    correct = 0
    for row_idx, true_lbl in enumerate(true_enc):
        seen = set()
        for pred_idx in indices[row_idx]:
            seen.add(int(pred_enc[pred_idx]))
            if len(seen) >= int(k):
                break
        if int(true_lbl) in seen:
            correct += 1
    return correct / len(true_enc)


def _as_cell_matrix(cells: Any) -> torch.Tensor | None:
    if cells is None:
        return None
    t = torch.as_tensor(cells).detach().float().cpu()
    if t.numel() == 0:
        return None
    return t.unsqueeze(0) if t.ndim == 1 else t.reshape(t.shape[0], -1)


def distribution_metrics(
    pred_delta: torch.Tensor,
    pred_cells: Sequence[Any],
    true_cells: Sequence[Any],
    control_mean: torch.Tensor | None,
    condition_names: Sequence[str],
) -> dict[str, float]:
    """Per-cell energy distance and top-5 effect kNN accuracy."""
    energies = []
    pred_eff, true_eff, pred_lbl, true_lbl = [], [], [], []
    ctrl = None if control_mean is None else control_mean.detach().float().cpu()

    for idx, cond in enumerate(condition_names):
        p_c = _as_cell_matrix(pred_cells[idx]) if idx < len(pred_cells) else None
        t_c = _as_cell_matrix(true_cells[idx]) if idx < len(true_cells) else None
        if p_c is None or t_c is None:
            continue
        energies.append(compute_energy_distance(p_c, t_c))
        if ctrl is not None:
            cm = (ctrl[0] if ctrl.shape[0] == 1 else ctrl[idx]).reshape(1, -1)
            if t_c.shape[1] == cm.shape[1]:
                pred_eff.append(pred_delta[idx].detach().float().cpu().reshape(1, -1))
                true_eff.append(t_c - cm)
                pred_lbl.append(str(cond))
                true_lbl.extend([str(cond)] * t_c.shape[0])

    energy = float(np.mean(energies)) if energies else 0.0
    knn_eff = (
        top5_knn_accuracy(torch.cat(pred_eff, 0), torch.cat(true_eff, 0), np.asarray(pred_lbl), np.asarray(true_lbl), k=5)
        if len(pred_eff) >= 2 and len(set(true_lbl)) >= 2
        else 0.0
    )
    return {
        "benchmark_distribution/energy_distance": round(energy, 4),
        "benchmark_distribution/top5_knn_accuracy_effect": round(float(knn_eff), 4),
    }


def tensor_payload_hash(payload: Mapping[str, Any], keys: Sequence[str]) -> str:
    """Deterministic 16-char SHA-256 hash over tensor keys in a payload."""
    hasher = hashlib.sha256()
    for key in keys:
        value = payload.get(key)
        if not isinstance(value, torch.Tensor):
            continue
        tensor = value.detach().cpu().contiguous()
        hasher.update(str(key).encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        hasher.update(str(tensor.dtype).encode("utf-8"))
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()[:16]


def build_reference_metadata(
    pred_delta: torch.Tensor,
    reference: Mapping[str, Any],
    *,
    dataset_name: str,
    include_distribution: bool,
    has_pred_cells: bool,
) -> dict[str, Any]:
    """Metadata dict with pinned target_hash / reference_hash matching strict evaluation."""
    meta: dict[str, Any] = {
        "n_conditions": int(pred_delta.shape[0]),
        "n_genes": int(pred_delta.shape[-1]),
        "has_control_mean": reference.get("control_mean") is not None,
        "has_perturb_mean": reference.get("perturb_mean") is not None,
        "has_deg_mask": reference.get("deg_mask") is not None,
        "has_top_deg_mask": reference.get("top_deg_mask") is not None,
        "has_pred_cells": bool(has_pred_cells),
        "has_true_cells": reference.get("true_cells") is not None,
        "dataset_name": reference.get("dataset_name", dataset_name),
        "method": "paint",
        "split": reference.get("split", "test"),
    }
    for key in ("normalization", "gene_space"):
        if key in reference:
            meta[key] = reference[key]
    if reference.get("gene_names") is not None:
        meta["n_gene_names"] = len(reference["gene_names"])
    meta.update({
        "predictions_path": None,
        "reference_path": None,
        "include_distribution": bool(include_distribution),
        "strict_reference": True,
        "target_hash": tensor_payload_hash(reference, ["target_delta"]),
        "reference_hash": tensor_payload_hash(
            reference, ["target_delta", "control_mean", "perturb_mean", "top_deg_mask"]
        ),
        "metric_schema": "perturb_benchmark_v1",
        "evaluator_entrypoint": "python -m paint.eval",
    })
    return meta


__all__ = [
    "cap_threads",
    "log",
    "set_seed",
    "count_params",
    "encode_cells",
    "build_banks",
    "_masked_pearson",
    "_direction",
    "fast_population_metrics",
    "compute_energy_distance",
    "top5_knn_accuracy",
    "distribution_metrics",
    "tensor_payload_hash",
    "build_reference_metadata",
]
