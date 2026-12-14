"""Component ablations (detachable). Arms and usage are in extras/README.md.

Each arm swaps ONE thing from the reported model and drives paint.train's loop through
its keyword seams, so the recipe is identical across arms (supports both training and
--eval-ckpt test scoring). Deleting extras/ leaves the core package untouched.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader

from paint.config import GRID, N_PATCHES, PATCH_DIM, WCOLS, WROWS, LossConfig, Paths, TrainConfig, get_dataset
from paint.eval import compute_train_center, eval_control_bottleneck, predict_population, score_against_reference
from paint.model import (
    ChunkedGeneDecoder,
    FootprintEncoder,
    _target_weighted,
    batch_recall_at_k,
    topk_abs_mask,
    weighted_pearson,
)
from paint.prepare import build_dataset, collate_batch, load_genept_lookup
from paint.train import default_model, train
from paint.utils import cap_threads, fast_population_metrics, log

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# footprint ablation: collapse each gene to its centroid pixel (drops the set pool)
# --------------------------------------------------------------------------- #

class MeanCoordFootprint(FootprintEncoder):
    """Footprint ablation: collapse each gene to its centroid coordinate, dropping the per-copy pool."""

    def _pixel_feats(self, slots: torch.Tensor) -> torch.Tensor:
        valid = slots >= 0
        safe = torch.where(valid, slots, torch.zeros_like(slots))
        patch = torch.div(safe, PATCH_DIM, rounding_mode="floor")
        within = safe % PATCH_DIM
        pr = (patch // GRID).float() / (GRID - 1)
        pc = (patch % GRID).float() / (GRID - 1)
        wr = (within // WCOLS).float() / (WROWS - 1)
        wc = (within % WCOLS).float() / (WCOLS - 1)
        coords = torch.stack([pr, pc, wr, wc], dim=-1)          # [B, G, S, 4]
        vf = valid.unsqueeze(-1).to(coords.dtype)
        cnt = valid.sum(-1, keepdim=True).clamp_min(1).to(coords.dtype)
        coords = (coords * vf).sum(-2) / cnt                    # [B, G, 4]
        args = coords.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1)
        feats = torch.cat([args.sin(), args.cos()], dim=-1).flatten(-2)
        e = self.coord_mlp(feats)
        return self.gene_pool(torch.cat([e, e, e], dim=-1))


# --------------------------------------------------------------------------- #
# GenePT prior ablation: add a gated LLM gene-embedding channel, or replace the
# footprint with it entirely (Scouter-faithful)
# --------------------------------------------------------------------------- #

class GenePTFootprint(FootprintEncoder):
    """Footprint ablation: add a gated GenePT prior channel (add), or use GenePT as the sole encoder (replace)."""

    def __init__(self, *, d_c: int = 384, genept_dim: int = 1536, genept_mode: str = "add") -> None:
        super().__init__(d_c=d_c)
        if genept_mode not in ("add", "replace"):
            raise ValueError(f"genept_mode must be add|replace, got {genept_mode!r}")
        self.genept_mode = genept_mode
        self.genept_proj = nn.Sequential(
            nn.LayerNorm(genept_dim), nn.Linear(genept_dim, d_c), nn.GELU(), nn.Linear(d_c, d_c))
        self.genept_gate = nn.Parameter(torch.zeros(1))

    def forward(self, gene_slot_tensor, gene_slot_mask, genept_cond=None):
        if self.genept_mode == "replace" and genept_cond is not None:
            return self.out_norm(self.genept_proj(genept_cond.to(self.out_norm.weight.dtype)))
        f_g = self._pixel_feats(gene_slot_tensor.long())
        gv = gene_slot_mask.to(f_g.dtype).unsqueeze(-1)
        f_sum = (f_g * gv).sum(1)
        f_mean = f_sum / gv.sum(1).clamp_min(1)
        base = self.compose(torch.cat([f_sum, f_mean], dim=-1))
        if self.genept_mode == "add" and genept_cond is not None:
            base = base + self.genept_gate * self.genept_proj(genept_cond.to(base.dtype))
        return self.out_norm(base)


class IdentityTransport(nn.Module):
    """Transport ablation: z1 = z0; the decoder still receives c (FiLM)."""

    def __init__(self, *, d_model: int = 768, d_z: int = 768) -> None:
        super().__init__()
        self.proj = None if d_model == d_z else nn.Linear(d_model, d_z)

    def forward(self, z0: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return z0 if self.proj is None else self.proj(z0)


class LinearTransport(nn.Module):
    """Transport ablation: one linear map of z0 plus a condition shift, no attention."""

    def __init__(self, *, d_z: int = 768, d_c: int = 384) -> None:
        super().__init__()
        self.proj = nn.Linear(d_z, d_z)
        self.shift = nn.Linear(d_c, d_z)
        self.norm = nn.LayerNorm(d_z)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, z0: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(z0) + self.shift(c).unsqueeze(1))


class MLPTransport(nn.Module):
    """Transport ablation: a simple per-token MLP + condition shift, no attention."""

    def __init__(self, *, d_model: int = 768, d_z: int = 768, d_c: int = 384,
                 n_tokens: int = 194, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_z))
        self.token_pos = nn.Parameter(torch.zeros(n_tokens, d_z))
        self.cond = nn.Sequential(
            nn.Linear(d_c, d_z), nn.GELU(), nn.Linear(d_z, d_z))
        self.mlp = nn.Sequential(
            nn.Linear(d_z, d_z), nn.GELU(), nn.Linear(d_z, d_z))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_z)
        nn.init.trunc_normal_(self.token_pos, std=0.02)

    def forward(self, z0: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.proj(z0) + self.token_pos
        h = h + self.cond(c).unsqueeze(1)
        h = h + self.drop(self.mlp(h))
        return self.norm(h)


class MembershipFootprint(nn.Module):
    """Condition ablation: 194-d Reactome membership of the target gene(s), no canvas geometry."""

    def __init__(self, *, mask_dir, d_c: int = 384, n_tokens: int = 194, n_roots: int = 21) -> None:
        super().__init__()
        mask_dir = Path(mask_dir)
        root = torch.load(mask_dir / "root_to_patch_mask.pt", map_location="cpu", weights_only=True).bool()
        sub = torch.load(mask_dir / "subtoken_to_patch_mask.pt", map_location="cpu", weights_only=True).bool()
        patch_to_token = torch.zeros(1024, n_tokens, dtype=torch.bool)
        patch_to_token[:, 1:1 + n_roots] = root.T
        patch_to_token[:, 1 + n_roots:] = sub.T
        self.register_buffer("patch_to_token", patch_to_token)
        self.mlp = nn.Sequential(nn.Linear(n_tokens, d_c), nn.GELU(), nn.Linear(d_c, d_c))
        self.out_norm = nn.LayerNorm(d_c)

    def forward(self, gene_slot_tensor: torch.Tensor, gene_slot_mask: torch.Tensor) -> torch.Tensor:
        slots = gene_slot_tensor.long()
        valid = (slots >= 0) & gene_slot_mask.bool().unsqueeze(-1)
        patches = torch.clamp(slots, min=0) // PATCH_DIM
        mem = self.patch_to_token[patches]                       # [B, G, S, T]
        mem = (mem & valid.unsqueeze(-1)).any(-2).to(self.mlp[0].weight.dtype)
        gv = valid.any(-1).to(mem.dtype).unsqueeze(-1)            # [B, G, 1]
        pooled = (mem * gv).sum(1) / gv.sum(1).clamp_min(1)
        return self.out_norm(self.mlp(pooled))


def _genept_forward(model, batch, z0, device):
    gc = batch.get("genept_cond")
    gc = gc.to(device) if gc is not None else None
    c = model.footprint(batch["gene_slot_tensor"].to(device),
                        batch["gene_slot_mask"].to(device), gc)
    z1 = model.transport(z0, c)
    delta = model.decoder(z1, c, batch["control_mean_gene"].to(device))
    return delta, z1


@torch.no_grad()
def _genept_score(model, dataset, z0, *, device, center=None):
    """Validation scorer that passes the GenePT prior, so selection matches training."""
    model.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_batch)
    preds, tgts = [], []
    for batch in loader:
        b = len(batch["condition_name"])
        gc = batch.get("genept_cond")
        gc = gc.to(device) if gc is not None else None
        with autocast("cuda", enabled=device.startswith("cuda")):
            c = model.footprint(batch["gene_slot_tensor"].to(device),
                                batch["gene_slot_mask"].to(device), gc)
            z1 = model.transport(z0.expand(b, -1, -1), c)
            delta = model.decoder(z1, c, batch["control_mean_gene"].to(device))
        preds.append(delta.float())
        tgts.append(batch["target_delta_gene"].float().to(device))
    m = fast_population_metrics(
        torch.cat(preds, 0),
        torch.cat(tgts, 0),
        center=None if center is None else center.to(device),
    )
    model.train()
    return m


# --------------------------------------------------------------------------- #
# decoder ablations: vary the per-gene query TABLE and the footprint FiLM
# --------------------------------------------------------------------------- #

class AblationDecoder(nn.Module):
    """Decoder ablation: swappable query table (free/shared/frozen_rand/lowrank_hash/index_code) + optional footprint FiLM."""

    def __init__(self, *, n_genes, latent_dim, context_dim, hidden_dim, num_heads,
                 gene_chunk_size, dropout, decoder_mode="free", decoder_rank=128,
                 cond_inject=True):
        super().__init__()
        if latent_dim % num_heads != 0:
            raise ValueError("latent_dim must be divisible by num_heads")
        self.n_genes = int(n_genes)
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.head_dim = latent_dim // num_heads
        self.gene_chunk_size = int(gene_chunk_size)
        self.decoder_mode = str(decoder_mode)
        self.decoder_rank = int(decoder_rank)
        self.cond_inject = bool(cond_inject)

        m = self.decoder_mode
        if m == "shared":
            self.gene_embedding = nn.Parameter(torch.zeros(1, latent_dim))
            nn.init.trunc_normal_(self.gene_embedding, std=0.02)
        elif m == "free":
            self.gene_embedding = nn.Embedding(n_genes, latent_dim)
        elif m == "frozen_rand":
            self.gene_embedding = nn.Embedding(n_genes, latent_dim)
            self.gene_embedding.weight.requires_grad_(False)
        elif m == "lowrank_hash":
            self.register_buffer("gene_code", torch.randn(n_genes, self.decoder_rank))
            self.code_adapter = nn.Linear(self.decoder_rank, latent_dim)
        elif m == "index_code":
            pe = torch.zeros(n_genes, latent_dim)
            pos = torch.arange(n_genes).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, latent_dim, 2).float() * (-math.log(10000.0) / latent_dim))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("gene_pe", pe)
        else:
            raise ValueError(f"decoder_mode must be free|shared|frozen_rand|lowrank_hash|index_code, got {m!r}")

        self.context_shift = nn.Linear(context_dim, latent_dim)
        self.context_scale = nn.Linear(context_dim, latent_dim)
        self.query_norm = nn.LayerNorm(latent_dim)
        self.token_norm = nn.LayerNorm(latent_dim)
        self.q_proj = nn.Linear(latent_dim, latent_dim)
        self.k_proj = nn.Linear(latent_dim, latent_dim)
        self.v_proj = nn.Linear(latent_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(latent_dim * 2 + 1),
            nn.Linear(latent_dim * 2 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    _attend = ChunkedGeneDecoder._attend

    def _base_query(self, ids):
        m = self.decoder_mode
        if m == "shared":
            return self.gene_embedding.expand(ids.shape[0], -1)
        if m in ("free", "frozen_rand"):
            return self.gene_embedding(ids)
        if m == "lowrank_hash":
            return self.code_adapter(self.gene_code[ids])
        return self.gene_pe[ids]  # index_code

    def forward(self, tokens, context, control_mean_gene):
        bsz = tokens.shape[0]
        key = self.token_norm(tokens)
        if self.cond_inject:
            shift = self.context_shift(context).unsqueeze(1)
            scale = self.context_scale(context).unsqueeze(1)
        outs = []
        for start in range(0, self.n_genes, self.gene_chunk_size):
            end = min(self.n_genes, start + self.gene_chunk_size)
            ids = torch.arange(start, end, device=tokens.device)
            base_q = self._base_query(ids).unsqueeze(0).expand(bsz, -1, -1)
            query = (self.query_norm(base_q * (1.0 + scale) + shift)
                     if self.cond_inject else self.query_norm(base_q))
            attn = self._attend(query, key)
            scalar = control_mean_gene[:, start:end].unsqueeze(-1).to(attn.dtype)
            outs.append(self.head(torch.cat([attn, query, scalar], dim=-1)).squeeze(-1))
        return torch.cat(outs, dim=1)


def make_layout_permutation(dataset, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n_pix = max(N_PATCHES * PATCH_DIM, int(dataset.canvas_pixel_indices.max().item()) + 1)
    return torch.randperm(n_pix, generator=g)


def apply_layout_permutation(dataset, perm: torch.Tensor) -> None:
    """Permute canvas pixels in both the render indices and cached footprint slots."""
    dataset.canvas_pixel_indices = perm[dataset.canvas_pixel_indices]
    if hasattr(dataset, "gene_to_pixels"):
        gp = dataset.gene_to_pixels
        dataset.gene_to_pixels = torch.where(gp >= 0, perm[gp.clamp_min(0)], gp)
    if hasattr(dataset, "payloads") and hasattr(dataset, "records"):
        for rec, payload in zip(dataset.records, dataset.payloads):
            payload["gene_slot_indices"] = dataset._gene_slot_indices(rec["condition_name"])


# --------------------------------------------------------------------------- #
# loss-range ablation: the general (pre-consolidation) objective with all the flags
# the core loss hardcodes to the adopted w100 + fg_w1 recipe
# --------------------------------------------------------------------------- #

@dataclass
class AblationLossConfig(LossConfig):
    full_genome_mag: bool = False     # (3) full-genome magnitude instead of the top-300 up-weight
    full_genome_pcc: bool = False     # (4) full-genome Pearson instead of the top-300 up-weight
    top300_weighted: bool = True      # (3)(4) top-300 up-weighted (the adopted default)
    direction_topk_frac: float = 1.0  # (5) direction over the top-frac |target|; 1.0 = full genome
    direction_on_deg: bool = False    # (5) direction over the adaptive DE mask instead


def _masked_mean(values, mask):
    mask = mask.bool()
    if mask.sum() == 0:
        return values.new_tensor(0.0)
    return values[mask].mean()


def _safe_pearson(x, y, mask, eps=1e-6):
    m = mask.to(x.dtype)
    n = m.sum(1)
    xm = (x * m).sum(1) / n.clamp_min(1)
    ym = (y * m).sum(1) / n.clamp_min(1)
    xc = (x - xm.unsqueeze(1)) * m
    yc = (y - ym.unsqueeze(1)) * m
    num = (xc * yc).sum(1)
    den = torch.sqrt((xc.square().sum(1) + eps) * (yc.square().sum(1) + eps))
    r = num / den
    valid = n >= 2
    return r[valid].mean() if bool(valid.any()) else x.new_tensor(0.0)


def ablation_population_loss(pred_delta, target_delta, top_deg_mask, cfg, *, deg_mask_gene=None):
    """The general objective used by the loss-range ablation (reproduces the
    pre-consolidation loss the adopted w100 + fg_w1 recipe was ablated against)."""
    elem = F.huber_loss(pred_delta, target_delta, reduction="none", delta=float(cfg.huber_delta))
    top_k = topk_abs_mask(target_delta, cfg.top_k)

    if cfg.direction_topk_frac and cfg.direction_topk_frac > 0.0:
        kdir = max(1, int(round(float(cfg.direction_topk_frac) * pred_delta.shape[1])))
        de = topk_abs_mask(target_delta, kdir)
    elif cfg.direction_on_deg and deg_mask_gene is not None and int(deg_mask_gene.bool().sum()) > 0:
        de = deg_mask_gene.bool()
    else:
        de = top_deg_mask.bool()
        if int(de.sum()) == 0:
            de = topk_abs_mask(target_delta, cfg.top_k)

    if cfg.top300_weighted:
        w300 = torch.where(top_k, torch.full_like(target_delta, float(cfg.top300_weight)),
                           torch.ones_like(target_delta))
        w300 = w300 / w300.mean(dim=1, keepdim=True).clamp_min(1e-6)
        pcc = weighted_pearson(pred_delta, target_delta, w300)
        mag_top = (elem * w300).mean()
    elif cfg.full_genome_pcc or cfg.full_genome_mag:
        pcc = (_safe_pearson(pred_delta, target_delta, torch.ones_like(top_k))
               if cfg.full_genome_pcc else _safe_pearson(pred_delta, target_delta, top_k))
        mag_top = elem.mean() if cfg.full_genome_mag else _masked_mean(elem, top_k)
    else:
        pcc = _safe_pearson(pred_delta, target_delta, top_k)
        mag_top = _masked_mean(elem, top_k)

    de = de.bool()
    signed = pred_delta[de] * torch.sign(target_delta[de])
    direction = F.relu(float(cfg.direction_margin) - signed).mean() if int(de.sum()) else pred_delta.new_tensor(0.0)

    loss = (cfg.w_mag_global * elem.mean()
            + cfg.w_mag_weighted * _target_weighted(elem, target_delta, cfg)
            + cfg.w_mag_top300 * mag_top
            + cfg.w_pcc_top300 * (1.0 - pcc)
            + cfg.w_direction * direction)
    parts = {"loss_total": loss.detach(), "pcc_top300": pcc.detach(),
             "train_recall@20": batch_recall_at_k(pred_delta.detach(), target_delta.detach(), 20)}
    return loss, parts


def _ablation_loss_fn(pred_delta, batch, device, cfg):
    return ablation_population_loss(
        pred_delta, batch["target_delta_gene"].to(device),
        batch["top_deg_mask_gene"].to(device), cfg,
        deg_mask_gene=batch["deg_mask_gene"].to(device))


def _loss_variant_cfg(variant: str, top300_weight: float) -> AblationLossConfig:
    if variant == "fullrange":   # (3)(4) full-genome, (5) direction over the top-5% |target|
        return AblationLossConfig(full_genome_mag=True, full_genome_pcc=True,
                                  top300_weighted=False, direction_topk_frac=0.05)
    if variant == "top300w":     # (3)(4) top-300 up-weighted with a chosen multiplier
        return AblationLossConfig(top300_weighted=True, top300_weight=top300_weight)
    if variant == "deg":         # (5) direction on the adaptive DE mask instead of full genome
        return AblationLossConfig(direction_topk_frac=0.0, direction_on_deg=True)
    if variant == "full_genome": # (3)(4) full-genome, (5) full-genome direction
        return AblationLossConfig(full_genome_mag=True, full_genome_pcc=True,
                                  top300_weighted=False, direction_topk_frac=1.0)
    if variant == "no_rank":     # drop Lrank only
        return AblationLossConfig(w_pcc_top300=0.0)
    if variant == "no_dir":      # drop Ldir only
        return AblationLossConfig(w_direction=0.0)
    if variant == "no_rank_dir": # drop both Lrank and Ldir
        return AblationLossConfig(w_pcc_top300=0.0, w_direction=0.0)
    raise ValueError(f"unknown loss variant {variant!r}")


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #

ARMS = ("none", "mean", "shuffle", "decoder", "nocond", "genept", "loss", "transport", "membership")

# core build_paint defaults, needed to reconstruct a swapped decoder
_D_C, _DEC_HIDDEN, _DEC_HEADS, _CHUNK = 384, 768, 8, 4096


def _seams(args):
    """-> dict of train() keyword seams for the requested ablation arm."""
    arm = args.ablation
    if arm in ("none", "shuffle"):
        seams = {}
    elif arm == "mean":
        def model_fn(paths, a, n_genes):
            model = default_model(paths, a, n_genes)
            model.footprint = MeanCoordFootprint(d_c=_D_C)
            return model
        seams = {"model_fn": model_fn}
    elif arm in ("decoder", "nocond"):
        mode = "free" if arm == "nocond" else args.decoder_mode
        cond = arm != "nocond"

        def model_fn(paths, a, n_genes):
            model = default_model(paths, a, n_genes)
            model.decoder = AblationDecoder(
                n_genes=n_genes, latent_dim=a.d_z, context_dim=_D_C, hidden_dim=_DEC_HIDDEN,
                num_heads=_DEC_HEADS, gene_chunk_size=_CHUNK, dropout=a.dropout,
                decoder_mode=mode, decoder_rank=args.decoder_rank, cond_inject=cond)
            return model
        seams = {"model_fn": model_fn}
    elif arm == "genept":
        if not args.genept_path:
            raise SystemExit("--ablation genept requires --genept-path")

        def model_fn(paths, a, n_genes):
            model = default_model(paths, a, n_genes)
            model.footprint = GenePTFootprint(d_c=_D_C, genept_mode=args.genept_mode)
            return model
        seams = {"model_fn": model_fn, "forward_fn": _genept_forward,
                 "score_fn": _genept_score, "genept_lookup": load_genept_lookup(args.genept_path)}
    elif arm == "loss":
        seams = {"loss_fn": _ablation_loss_fn,
                 "loss_cfg": _loss_variant_cfg(args.loss_variant, args.top300_weight)}
    elif arm == "transport":
        def model_fn(paths, a, n_genes):
            model = default_model(paths, a, n_genes)
            if args.transport_mode == "identity":
                model.transport = IdentityTransport(d_model=a.d_model if hasattr(a, "d_model") else 768,
                                                    d_z=a.d_z)
            elif args.transport_mode == "mlp":
                model.transport = MLPTransport(d_model=a.d_model if hasattr(a, "d_model") else 768,
                                               d_z=a.d_z, d_c=_D_C, n_tokens=194,
                                               dropout=a.dropout)
            else:
                model.transport = LinearTransport(d_z=a.d_z, d_c=_D_C)
            return model
        seams = {"model_fn": model_fn}
    elif arm == "membership":
        def model_fn(paths, a, n_genes):
            model = default_model(paths, a, n_genes)
            model.footprint = MembershipFootprint(mask_dir=paths.masks, d_c=_D_C)
            return model
        seams = {"model_fn": model_fn}
    else:
        raise ValueError(arm)

    if arm == "shuffle":
        state = {}

        def dataset_hook(ds, split):
            if "perm" not in state:
                state["perm"] = make_layout_permutation(ds, args.seed)
                log("canvas layout permuted identically for encoder and footprint")
            apply_layout_permutation(ds, state["perm"])
        seams["dataset_hook"] = dataset_hook
    return seams


def evaluate_ablation(args) -> dict:
    """Evaluate a trained ablation checkpoint on the test split against the strict reference."""
    blob = torch.load(args.eval_ckpt, map_location="cpu", weights_only=False)
    saved = blob.get("args", {})
    ea = argparse.Namespace(**vars(args))
    if args.ablation == "none" and "ablation" in saved:
        ea.ablation = saved["ablation"]
        for key in ("transport_mode", "decoder_mode", "decoder_rank", "genept_mode", "setting", "d_z", "transport_depth", "seed"):
            if key in saved:
                setattr(ea, key, saved[key])
    else:
        for key in ("setting", "d_z", "transport_depth"):
            if key in saved:
                setattr(ea, key, saved[key])
    if not ea.genept_path and saved.get("genept_path"):
        ea.genept_path = saved["genept_path"]
    ea.dropout = 0.0
    ea.pretrained_encoder = False
    ea.encoder_ckpt = None
    ea.from_scratch = True  # encoder weights come from ckpt state_dict

    seams = _seams(ea)
    setting = getattr(ea, "setting", "ood")
    strategy = None if setting == "ood" else "cell_holdout"
    paths = Paths.resolve()
    spec = get_dataset(ea.dataset)
    lookup = seams.get("genept_lookup")
    train_ds = build_dataset(paths, spec, "train", strategy=strategy, seed=42, genept_lookup=lookup)
    test_ds = build_dataset(paths, spec, "test", strategy=strategy, seed=42, genept_lookup=lookup)
    if "dataset_hook" in seams:
        seams["dataset_hook"](train_ds, "train")
        seams["dataset_hook"](test_ds, "test")

    model_fn = seams.get("model_fn", default_model)
    model = model_fn(paths, ea, int(train_ds.n_genes)).to(DEVICE)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()

    z0 = eval_control_bottleneck(
        model, train_ds, device=DEVICE, control_bank=ea.control_bank, z0_pool=ea.z0_pool
    )
    if ea.ablation == "genept":
        loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate_batch)
        preds, names, tgts, degs = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                b = len(batch["condition_name"])
                gc = batch.get("genept_cond")
                gc = gc.to(DEVICE) if gc is not None else None
                with autocast("cuda", enabled=DEVICE.startswith("cuda")):
                    c = model.footprint(batch["gene_slot_tensor"].to(DEVICE), batch["gene_slot_mask"].to(DEVICE), gc)
                    z1 = model.transport(z0.expand(b, -1, -1), c)
                    d = model.decoder(z1, c, batch["control_mean_gene"].to(DEVICE))
                preds.append(d.float().cpu())
                names += [str(n) for n in batch["condition_name"]]
                tgts.append(batch["target_delta_gene"].float())
                degs.append(batch["deg_mask_gene"].bool())
        delta = torch.cat(preds, 0)
        targets, deg_mask = torch.cat(tgts, 0), torch.cat(degs, 0)
    else:
        delta, names, truth = predict_population(model, test_ds, z0, device=DEVICE)
        targets, deg_mask = truth["target_delta"], truth["deg_mask"]

    ref_path = (
        paths.reference(spec.reference_key)
        if setting == "ood"
        else paths.references / f"{spec.reference_key}_nonood_test_reference.pt"
    )
    if ref_path.exists():
        reference = torch.load(ref_path, map_location="cpu", weights_only=False)
        metrics = score_against_reference(delta, test_ds.gene_names, names, train_ds, reference, device=DEVICE)
    else:
        center = compute_train_center(train_ds)
        metrics = fast_population_metrics(
            delta.to(DEVICE), targets.to(DEVICE), deg_mask.to(DEVICE), center=center.to(DEVICE)
        )

    label = (
        f"transport_{ea.transport_mode}" if ea.ablation == "transport"
        else f"genept_{ea.genept_mode}" if ea.ablation == "genept"
        else f"decoder_{ea.decoder_mode}" if ea.ablation == "decoder"
        else ea.ablation
    )
    log(f"scored {args.eval_ckpt} ({delta.shape[0]} conditions, ablation={label})")
    print(json.dumps(metrics, indent=2))
    out_path = Path(args.out) / "test.json" if Path(args.out).suffix != ".json" else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"metrics": metrics, "ablation": label, "setting": setting}
    with out_path.open("w") as fh:
        json.dump(result, fh, indent=2)
    return result


def main() -> None:
    cap_threads()
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ablation", choices=ARMS, default="none")
    p.add_argument("--dataset", default="norman",
                   choices=["norman", "adamson", "replogle_k562ess", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat"])
    p.add_argument("--setting", default="ood", choices=["ood", "nonood"])
    p.add_argument("--eval-ckpt", default=None,
                   help="optional: score a trained ablation checkpoint on test instead of training")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=d.seed)
    # arm options
    p.add_argument("--decoder-mode", default="frozen_rand",
                   choices=["shared", "frozen_rand", "lowrank_hash", "index_code"],
                   help="query-table variant for --ablation decoder")
    p.add_argument("--decoder-rank", type=int, default=128, help="code dim for lowrank_hash")
    p.add_argument("--genept-mode", default="add", choices=["add", "replace"])
    p.add_argument("--genept-path", default="", help="GenePT pickle {symbol: vector}")
    p.add_argument("--loss-variant", default="fullrange",
                   choices=["fullrange", "top300w", "deg", "full_genome", "no_rank", "no_dir", "no_rank_dir"])
    p.add_argument("--top300-weight", type=float, default=50.0)
    p.add_argument("--transport-mode", default="identity", choices=["identity", "linear", "mlp"],
                   help="transport variant for --ablation transport")
    # training knobs (shared with paint.train)
    p.add_argument("--pretrained-encoder", action="store_true", default=False,
                   help="load and freeze $PAINT_ROOT/checkpoints/encoder.pt instead of training from scratch")
    p.add_argument("--encoder-ckpt", type=str, default=None,
                   help="optional pretrained encoder checkpoint path (freezes encoder)")
    p.add_argument("--from-scratch", action="store_true", default=True,
                   help="train encoder end-to-end from random initialization (default)")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--enc-lr", type=float, default=d.enc_lr)
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=d.max_steps)
    p.add_argument("--warmup", type=int, default=d.warmup)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--ctrl-batch", type=int, default=d.ctrl_batch)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=d.grad_ckpt)
    p.add_argument("--transport-depth", type=int, default=d.transport_depth)
    p.add_argument("--d-z", type=int, default=d.d_z)
    p.add_argument("--lambda-latent", type=float, default=d.lambda_latent)
    p.add_argument("--control-bank", type=int, default=d.control_bank)
    p.add_argument("--z0-pool", type=int, default=d.z0_pool)
    p.add_argument("--z1-cells", type=int, default=d.z1_cells)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    args = p.parse_args()

    if args.eval_ckpt is not None:
        evaluate_ablation(args)
        return

    Path(args.out).mkdir(parents=True, exist_ok=True)
    log(f"ablation={args.ablation} dataset={args.dataset} seed={args.seed}")
    result = train(args, **_seams(args))
    with (Path(args.out) / "ablation.json").open("w") as fh:
        json.dump({"ablation": args.ablation, "seed": args.seed, **result}, fh, indent=2)


if __name__ == "__main__":
    main()
