"""Interpretability, duplication, and causal token-intervention probes (detachable).

  bottleneck     6-fold leave-conditions-out Ridge (alpha=100) probe mapping each
                 pathway token's displacement Dz[t] = z1[t] - z0[t] to dysregulation.
  redundancy     Canvas copy count vs. response strength (with copy count == 1 null).
  duplication    Per-gene prediction error stratified by canvas copy count (requires --ckpt).
  intervention   Causal pathway-token replacement on test (requires --ckpt).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from paint.config import PATCH_DIM, Paths, get_dataset
from paint.eval import eval_control_bottleneck, predict_population
from paint.model import build_paint, ensure_patch_major_pixels
from paint.prepare import build_dataset, collate_batch, parse_gene_condition
from paint.utils import cap_threads, encode_cells, log

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BINS = [(1, 1), (2, 3), (4, 10), (11, 50), (51, 456)]
N_ROOT, N_SUB = 21, 172
TOKEN0 = 1 + N_ROOT


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import rankdata

    if len(a) < 2:
        return float("nan")
    ar, br = rankdata(a), rankdata(b)
    ar, br = ar - ar.mean(), br - br.mean()
    denom = float(np.linalg.norm(ar) * np.linalg.norm(br))
    return float((ar @ br) / denom) if denom > 0 else float("nan")


def _load_patch_major_g2p(paths: Paths) -> torch.Tensor:
    meta_path = paths.indices / "metadata.pt"
    meta = torch.load(meta_path, map_location="cpu", weights_only=True) if meta_path.exists() else None
    raw = torch.load(paths.indices / "gene_to_pixels.pt", map_location="cpu", weights_only=True).long()
    return ensure_patch_major_pixels(raw, meta)


def token_gene_matrix(paths: Paths, n_genes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, G] membership: which genes fall under each pathway token, and counts."""
    root = torch.load(paths.masks / "root_to_patch_mask.pt", map_location="cpu", weights_only=True).bool()
    sub = torch.load(paths.masks / "subtoken_to_patch_mask.pt", map_location="cpu", weights_only=True).bool()
    tok_patch = torch.cat([torch.ones(1, root.shape[1], dtype=torch.bool), root, sub], 0)

    g2p = _load_patch_major_g2p(paths)
    valid = g2p >= 0
    gene_ids = torch.arange(n_genes, dtype=torch.long).unsqueeze(1).expand_as(g2p)[valid]
    patches = torch.div(g2p[valid], PATCH_DIM, rounding_mode="floor")
    p2g = torch.zeros(tok_patch.shape[1], n_genes, dtype=torch.float32)
    p2g[patches, gene_ids] = 1.0
    tg = (tok_patch.float() @ p2g > 0).float()
    return tg, tg.sum(1).clamp_min(1.0)


def run_linear_probe(
    dz: np.ndarray,
    target_activity: np.ndarray,
    token_mask: np.ndarray,
    *,
    center: bool = True,
    alpha: float = 100.0,
    kfold: int = 6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-conditions-out Ridge probe from token delta Dz [C, T, D] -> activity [C, T]."""
    n_cond, n_tokens, dim = dz.shape
    k = max(2, min(int(kfold), n_cond))
    perm = np.random.RandomState(seed).permutation(n_cond)
    folds = [perm[i::k] for i in range(k)]

    yhat = np.full((n_cond, n_tokens), np.nan, dtype=np.float64)
    targ = np.full((n_cond, n_tokens), np.nan, dtype=np.float64)
    uf = token_mask.astype(np.float64)

    for tec in folds:
        trc = np.setdiff1d(np.arange(n_cond), tec)
        cnt = uf[trc].sum(0)
        valid = cnt >= 2
        if not valid.any():
            continue
        if center:
            mu_x = np.einsum("nt,ntd->td", uf[trc], dz[trc]) / np.maximum(cnt[:, None], 1.0)
            mu_y = (uf[trc] * target_activity[trc]).sum(0) / np.maximum(cnt, 1.0)
        else:
            mu_x = np.zeros((n_tokens, dim), dtype=np.float64)
            mu_y = np.zeros(n_tokens, dtype=np.float64)

        xc, yc = dz - mu_x[None], target_activity - mu_y[None]
        mtr = token_mask[trc] & valid[None]
        mte = token_mask[tec] & valid[None]
        if not mtr.any() or not mte.any():
            continue

        xtr, ytr = xc[trc][mtr], yc[trc][mtr]
        md, sd = xtr.mean(0), xtr.std(0) + 1e-6
        xtr = (xtr - md) / sd
        w = np.linalg.solve(xtr.T @ xtr + float(alpha) * np.eye(dim, dtype=np.float64), xtr.T @ ytr)

        rows, cols = np.where(mte)
        yhat[tec[rows], cols] = ((xc[tec][mte] - md) / sd) @ w
        targ[tec[rows], cols] = yc[tec][mte]
    return yhat, targ


def per_condition_spearman(
    yhat: np.ndarray, target: np.ndarray, *, min_tokens: int = 5
) -> np.ndarray:
    """Per-condition Spearman across finite scored pathway tokens."""
    out = np.full(yhat.shape[0], np.nan, dtype=np.float64)
    for c in range(yhat.shape[0]):
        m = np.isfinite(yhat[c]) & np.isfinite(target[c])
        if int(m.sum()) >= min_tokens:
            out[c] = _spearman(yhat[c, m], target[c, m])
    return out


def _reinit_encoder(model: nn.Module) -> None:
    for mod in model.encoder.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    for name, param in model.encoder.named_parameters():
        if ("embed" in name or "token" in name) and param.dim() >= 1:
            nn.init.trunc_normal_(param, std=0.02)
        param.requires_grad_(False)


def _load_encoder(model: nn.Module, ckpt_path: Path) -> None:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    if any(str(k).startswith("_orig_mod.") for k in state):
        state = {str(k).replace("_orig_mod.", ""): v for k, v in state.items()}
    enc_sd = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    model.encoder.load_state_dict(enc_sd or state, strict=True)
    for param in model.encoder.parameters():
        param.requires_grad_(False)


def probe_bottleneck(
    model,
    train_ds,
    test_ds,
    paths: Paths,
    *,
    n_cells: int = 256,
    alpha: float = 100.0,
    kfold: int = 6,
    cpix: torch.Tensor | None = None,
    cgene: torch.Tensor | None = None,
) -> dict:
    """Linear Ridge readout from bottleneck Dz[t] to true pathway activity change."""
    n_genes = int(test_ds.n_genes)
    tg, cnt = token_gene_matrix(paths, n_genes)
    tg, cnt = tg.to(DEVICE), cnt.to(DEVICE)

    cpix_d = (train_ds.canvas_pixel_indices if cpix is None else cpix).to(DEVICE)
    cgene_d = (train_ds.canvas_gene_indices if cgene is None else cgene).to(DEVICE)

    ctrl = train_ds._sample_cells(train_ds.records[0]["control_indices"], 512, salt=777)
    z0 = encode_cells(model, ctrl, cpix_d, cgene_d, device=DEVICE).mean(0)

    n_cond, n_tokens = len(test_ds.records), int(z0.shape[0])
    dz = np.zeros((n_cond, n_tokens, int(z0.shape[1])), dtype=np.float64)
    true_act = np.zeros((n_cond, n_tokens), dtype=np.float64)

    for i, rec in enumerate(test_ds.records):
        cells = test_ds._sample_cells(rec["perturb_indices"], n_cells, salt=1000 + i)
        z1 = encode_cells(model, cells, cpix_d, cgene_d, device=DEVICE).mean(0)
        dz[i] = (z1 - z0).cpu().numpy()
        target = test_ds[i]["target_delta_gene"].float().to(DEVICE)
        true_act[i] = ((target.abs() @ tg.t()) / cnt).cpu().numpy()

    sub_start = 1 + int(getattr(model.encoder, "n_roots", 21))
    sub_mask = np.zeros((n_cond, n_tokens), dtype=bool)
    sub_mask[:, sub_start:] = True
    all_mask = np.zeros((n_cond, n_tokens), dtype=bool)
    all_mask[:, 1:] = True

    yhat_sub, targ_sub = run_linear_probe(dz, true_act, sub_mask, center=True, alpha=alpha, kfold=kfold)
    pc_sub = per_condition_spearman(yhat_sub, targ_sub)
    finite_pc = pc_sub[np.isfinite(pc_sub)]
    ok_sub = np.isfinite(yhat_sub) & np.isfinite(targ_sub)

    yhat_all, targ_all = run_linear_probe(dz, true_act, all_mask, center=True, alpha=alpha, kfold=kfold)
    pc_all = per_condition_spearman(yhat_all, targ_all)
    finite_all = pc_all[np.isfinite(pc_all)]

    return {
        "n_conditions": int(finite_pc.size),
        "kfold": int(max(2, min(int(kfold), n_cond))),
        "alpha": float(alpha),
        "spearman_median": round(float(np.median(finite_pc)), 4) if finite_pc.size else float("nan"),
        "spearman_mean": round(float(finite_pc.mean()), 4) if finite_pc.size else float("nan"),
        "pooled_spearman": round(_spearman(yhat_sub[ok_sub], targ_sub[ok_sub]), 4) if ok_sub.any() else float("nan"),
        "all_tokens_spearman_median": round(float(np.median(finite_all)), 4) if finite_all.size else float("nan"),
    }


def probe_redundancy(dataset, paths: Paths) -> dict:
    """Copy count vs. perturbation strength, with copy count == 1 null."""
    cc = torch.load(paths.indices / "gene_copy_count.pt", map_location="cpu", weights_only=True).numpy()
    meta = torch.load(paths.indices / "metadata.pt", map_location="cpu", weights_only=True)
    name_to_idx = {str(g): i for i, g in enumerate(meta["gene_names"])}

    copies, n_deg = [], []
    for i, rec in enumerate(dataset.records):
        targets = parse_gene_condition(rec["condition_name"])
        idx = [name_to_idx[g] for g in targets if g in name_to_idx]
        if not idx:
            continue
        delta = dataset[i]["target_delta_gene"].numpy()
        copies.append(float(np.median(cc[idx])))
        n_deg.append(int((np.abs(delta) > 0.5).sum()))
    copies_arr, n_deg_arr = np.array(copies), np.array(n_deg)
    if copies_arr.size < 3:
        return {"error": "too few conditions with resolvable target genes"}

    edges = [-np.inf, *np.quantile(copies_arr, [0.25, 0.5, 0.75]), np.inf]
    by_quartile = {
        f"Q{k + 1}": round(float(n_deg_arr[(copies_arr > edges[k]) & (copies_arr <= edges[k + 1])].mean()), 1)
        for k in range(4)
        if ((copies_arr > edges[k]) & (copies_arr <= edges[k + 1])).any()
    }
    single = copies_arr <= 1.0
    return {
        "n_conditions": int(copies_arr.size),
        "median_copies_perturbed": float(np.median(copies_arr)),
        "spearman_copies_vs_n_deg": round(_spearman(copies_arr, n_deg_arr), 4),
        "mean_n_deg_by_copy_quartile": by_quartile,
        "n_single_copy_null": int(single.sum()),
        "mean_n_deg_single_copy": (round(float(n_deg_arr[single].mean()), 1) if single.any() else None),
    }


def _load_full_model(paths: Paths, ckpt: str, n_genes: int):
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved = blob.get("args", {})
    model = build_paint(
        encoder_ckpt=None, mask_dir=paths.masks, n_genes=n_genes,
        d_z=saved.get("d_z", 768), transport_depth=saved.get("transport_depth", 2), dropout=0.0,
    ).to(DEVICE)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()
    return model


def probe_duplication(args, paths: Paths, spec) -> dict:
    """Per-gene prediction error stratified by canvas copy count."""
    train_ds = build_dataset(paths, spec, "train")
    test_ds = build_dataset(paths, spec, args.split)
    model = _load_full_model(paths, args.ckpt, int(train_ds.n_genes))
    z0 = eval_control_bottleneck(model, train_ds, device=DEVICE, control_bank=args.control_bank, z0_pool=args.z0_pool)
    pred, _, truth = predict_population(model, test_ds, z0, device=DEVICE)
    target = truth["target_delta"]
    copy = torch.load(paths.indices / "gene_copy_count.pt", map_location="cpu", weights_only=False).long()

    abs_err = (pred - target).abs()
    per_gene = abs_err.mean(0)
    per_gene_t = target.abs().mean(0)
    per_gene_rel = per_gene / (per_gene_t + 1e-8)
    top = target.abs().topk(min(300, target.shape[1]), dim=1).indices
    top_mask = torch.zeros_like(target, dtype=torch.bool).scatter_(1, top, True)
    top_err = (abs_err * top_mask).sum(0) / top_mask.sum(0).clamp_min(1)

    rows = []
    for lo, hi in BINS:
        m = (copy >= lo) & (copy <= hi)
        n = int(m.sum())
        if n > 0:
            rows.append({
                "copy_bin": f"{lo}-{hi}" if lo != hi else str(lo), "n_genes": n,
                "copy_mean": float(copy[m].float().mean()),
                "abs_err_mean": float(per_gene[m].mean()),
                "target_abs_mean": float(per_gene_t[m].mean()),
                "rel_err_mean": float(per_gene_rel[m].mean()),
                "top300_abs_err_mean": float(top_err[m].mean()),
            })
    lc = torch.log1p(copy.float())
    return {
        "dataset": args.dataset, "ckpt": args.ckpt, "n_conditions": int(pred.shape[0]),
        "n_genes": int(pred.shape[1]), "bins": rows,
        "corr": {
            "pearson_logcopy_abs_err": float(torch.corrcoef(torch.stack([lc, per_gene]))[0, 1]),
            "pearson_logcopy_rel_err": float(torch.corrcoef(torch.stack([lc, per_gene_rel]))[0, 1]),
            "pearson_copy_abs_err": float(torch.corrcoef(torch.stack([copy.float(), per_gene]))[0, 1]),
        },
    }


def probe_intervention(args, paths: Paths, spec) -> dict:
    """Causal pathway-token replacement intervention on the test split."""
    train_ds = build_dataset(paths, spec, "train")
    test_ds = build_dataset(paths, spec, args.split)
    n_genes = int(test_ds.n_genes)
    model = _load_full_model(paths, args.ckpt, n_genes)

    g2p = _load_patch_major_g2p(paths).to(DEVICE)
    valid = g2p >= 0
    patches = torch.clamp(g2p, min=0) // PATCH_DIM
    submask = torch.load(paths.masks / "subtoken_to_patch_mask.pt", map_location="cpu", weights_only=True).to(DEVICE)
    member = torch.zeros(n_genes, N_SUB, dtype=torch.bool, device=DEVICE)
    for t in range(N_SUB):
        member[:, t] = (submask[t][patches] & valid).any(-1)
    counts = member.sum(0)

    z0 = eval_control_bottleneck(model, train_ds, device=DEVICE, control_bank=args.control_bank, z0_pool=args.z0_pool)
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    rows, n_cond = [], 0
    with torch.no_grad():
        for batch in loader:
            b = len(batch["condition_name"])
            if args.max_conditions and n_cond >= args.max_conditions:
                break
            out = model(
                z0=z0.expand(b, -1, -1),
                gene_slot_tensor=batch["gene_slot_tensor"].to(DEVICE),
                gene_slot_mask=batch["gene_slot_mask"].to(DEVICE),
                control_mean_gene=batch["control_mean_gene"].to(DEVICE),
            )
            z1, c, delta = out["z1"], out["c"], out["delta"]
            true = batch["target_delta_gene"].to(DEVICE)
            slots = batch["gene_slot_tensor"].to(DEVICE)
            gmask = batch["gene_slot_mask"].to(DEVICE).bool()
            ctrl_mean = batch["control_mean_gene"].to(DEVICE)
            base_err = (delta - true).abs()

            for bi in range(b):
                if args.max_conditions and n_cond >= args.max_conditions:
                    break
                n_cond += 1
                sb, gb = slots[bi], gmask[bi]
                vb = (sb >= 0) & gb.unsqueeze(-1)
                pb = torch.clamp(sb, min=0) // PATCH_DIM
                tm = (submask[:, pb] & vb.unsqueeze(0)).any(-1).any(-1)
                tgt = torch.nonzero(tm & (counts >= 20), as_tuple=False).flatten().tolist()
                if not tgt:
                    continue
                tgt_set = set(tgt)
                z1b, cb, cm, tb, eb = z1[bi:bi + 1], c[bi:bi + 1], ctrl_mean[bi:bi + 1], true[bi], base_err[bi]
                for t in tgt:
                    mt = member[:, t]
                    if int(mt.sum()) < 20:
                        continue
                    nt = ~mt
                    zi = z1b.clone()
                    zi[:, TOKEN0 + t] = z0[:, TOKEN0 + t]
                    di = model.decoder(zi, cb, cm)[0]
                    d = (di - tb).abs() - eb
                    cand = [j for j in range(N_SUB) if j not in tgt_set and 20 <= int(counts[j]) <= max(20, int(2 * counts[t]))]
                    if not cand:
                        cand = [j for j in range(N_SUB) if j not in tgt_set and int(counts[j]) >= 20]
                    r = int(cand[torch.randint(len(cand), (1,)).item()]) if cand else -1
                    spec_r = float("nan")
                    if r >= 0:
                        zr = z1b.clone()
                        zr[:, TOKEN0 + r] = z0[:, TOKEN0 + r]
                        dr = model.decoder(zr, cb, cm)[0]
                        dr_ = (dr - tb).abs() - eb
                        spec_r = float(dr_[mt].mean() - dr_[nt].mean())
                    rows.append({
                        "condition": batch["condition_name"][bi], "token": t, "n_member": int(mt.sum()),
                        "spec": float(d[mt].mean() - d[nt].mean()), "spec_rand": spec_r,
                        "err_member_delta": float(d[mt].mean()), "err_nonmember_delta": float(d[nt].mean()),
                        "base_err_member": float(eb[mt].mean()),
                    })
                if len(tgt) > 1:
                    mt = member[:, tgt].any(1)
                    if int(mt.sum()) >= 20:
                        zi = z1b.clone()
                        zi[:, [TOKEN0 + t for t in tgt]] = z0[:, [TOKEN0 + t for t in tgt]]
                        di = model.decoder(zi, cb, cm)[0]
                        d = (di - tb).abs() - eb
                        rows.append({
                            "condition": batch["condition_name"][bi], "token": "combined",
                            "n_member": int(mt.sum()), "spec": float(d[mt].mean() - d[~mt].mean()),
                            "spec_rand": float("nan"), "err_member_delta": float(d[mt].mean()),
                            "err_nonmember_delta": float(d[~mt].mean()), "base_err_member": float(eb[mt].mean()),
                        })

    def agg(key):
        vals = [r[key] for r in rows if isinstance(r[key], (int, float)) and math.isfinite(r[key])]
        if not vals:
            return None
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
        return {"n": len(vals), "mean": m, "sem": sd / max(len(vals) ** 0.5, 1),
                "positive_frac": sum(v > 0 for v in vals) / len(vals)}

    summary = {
        "dataset": args.dataset, "n_conditions": n_cond, "rows": len(rows),
        "spec": agg("spec"), "spec_rand": agg("spec_rand"),
        "member_delta": agg("err_member_delta"), "nonmember_delta": agg("err_nonmember_delta"),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    cap_threads()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probe", choices=["bottleneck", "redundancy", "duplication", "intervention"], required=True)
    p.add_argument("--dataset", default="norman",
                   choices=["norman", "adamson", "replogle_k562ess", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat"])
    p.add_argument("--ckpt", default=None, help="checkpoint path (required for ckpt/duplication/intervention)")
    p.add_argument("--encoder-mode", default="auto", choices=["auto", "pretrained", "random", "ckpt"])
    p.add_argument("--kfold", type=int, default=6)
    p.add_argument("--shuffle-canvas", action="store_true")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--control-bank", type=int, default=512)
    p.add_argument("--z0-pool", type=int, default=64)
    p.add_argument("--max-conditions", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    paths = Paths.resolve()
    spec = get_dataset(args.dataset)
    if args.probe in ("duplication", "intervention"):
        if not args.ckpt:
            p.error(f"--probe {args.probe} requires --ckpt")
        result = probe_duplication(args, paths, spec) if args.probe == "duplication" else probe_intervention(args, paths, spec)
    elif args.probe == "redundancy":
        result = probe_redundancy(build_dataset(paths, spec, args.split), paths)
    else:
        ds = build_dataset(paths, spec, args.split)
        mode = ("ckpt" if args.ckpt else ("pretrained" if paths.encoder_ckpt.exists() else "random")) if args.encoder_mode == "auto" else args.encoder_mode
        if mode == "ckpt" and not args.ckpt:
            p.error("--encoder-mode ckpt requires --ckpt")
        train_ds = ds if args.split == "train" else build_dataset(paths, spec, "train")
        model = build_paint(
            encoder_ckpt=(paths.encoder_ckpt if mode == "pretrained" else None),
            mask_dir=paths.masks, n_genes=int(ds.n_genes), dropout=0.0,
        ).to(DEVICE)
        if mode == "random":
            _reinit_encoder(model)
        elif mode == "ckpt":
            _load_encoder(model, Path(args.ckpt))
        model.eval()

        cpix = cgene = None
        if args.shuffle_canvas:
            try:
                from extras.ablations import make_layout_permutation
            except ImportError:
                from ablations import make_layout_permutation
            perm = make_layout_permutation(train_ds, seed=42)
            cpix = perm[train_ds.canvas_pixel_indices]
            cgene = train_ds.canvas_gene_indices

        result = probe_bottleneck(model, train_ds, ds, paths, kfold=args.kfold, cpix=cpix, cgene=cgene)
        result["encoder_mode"] = mode
        result["shuffled_canvas"] = bool(args.shuffle_canvas)

    summary = result.get("summary", result) if isinstance(result, dict) and args.probe == "intervention" else result
    log(f"{args.probe}: {summary}")
    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
