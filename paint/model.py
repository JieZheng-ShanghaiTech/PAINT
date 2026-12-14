"""PAINT architecture: canvas rendering, ViT+Perceiver encoder, transport, decoder, and loss."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import (
    CANVAS_H,
    CANVAS_W,
    GRID,
    GRID_H,
    GRID_W,
    INDEX_LAYOUT,
    N_PATCHES,
    PATCH_DIM,
    PATCH_H,
    PATCH_W,
    WCOLS,
    WROWS,
    LossConfig,
)


# --------------------------------------------------------------------------- #
# Canvas rendering & patch-major index conversion
# --------------------------------------------------------------------------- #

def ensure_patch_major_pixels(
    pixels: torch.Tensor,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Convert legacy scanline indices (y * 352 + x) to patch-major (patch * 154 + within)."""
    if metadata is not None and metadata.get("index_layout") == INDEX_LAYOUT:
        return pixels
    valid = pixels >= 0
    safe = pixels.clamp_min(0)
    y = torch.div(safe, CANVAS_W, rounding_mode="floor")
    x = safe % CANVAS_W
    patch_idx = torch.div(y, PATCH_H, rounding_mode="floor") * GRID_W + torch.div(x, PATCH_W, rounding_mode="floor")
    within_idx = (y % PATCH_H) * PATCH_W + (x % PATCH_W)
    mapped = patch_idx * PATCH_DIM + within_idx
    return torch.where(valid, mapped, pixels)


def gene_to_canvas(
    gene_batch: torch.Tensor,
    canvas_pixel_indices: torch.Tensor,
    canvas_gene_indices: torch.Tensor,
    *,
    n_patches: int = N_PATCHES,
    patch_dim: int = PATCH_DIM,
) -> torch.Tensor:
    """Render expression vectors [B, G] onto the pathway canvas [B, 1024, 154]."""
    flat = gene_batch.new_zeros((gene_batch.shape[0], n_patches * patch_dim))
    flat[:, canvas_pixel_indices] = gene_batch[:, canvas_gene_indices]
    return flat.view(gene_batch.shape[0], n_patches, patch_dim)


def canvas_to_gene(
    canvas_batch: torch.Tensor,
    canvas_pixel_indices: torch.Tensor,
    canvas_gene_indices: torch.Tensor,
    n_genes: int,
) -> torch.Tensor:
    """Pool canvas copies [B, 1024, 154] back to gene level [B, G] by averaging."""
    flat = canvas_batch.reshape(canvas_batch.shape[0], -1)
    vals = flat[:, canvas_pixel_indices]
    out = vals.new_zeros((canvas_batch.shape[0], n_genes))
    cnt = vals.new_zeros((canvas_batch.shape[0], n_genes))
    idx = canvas_gene_indices.unsqueeze(0).expand(canvas_batch.shape[0], -1)
    out.scatter_add_(1, idx, vals)
    cnt.scatter_add_(1, idx, torch.ones_like(vals))
    return out / cnt.clamp_min(1.0)


# --------------------------------------------------------------------------- #
# ViT + Perceiver pathway encoder
# --------------------------------------------------------------------------- #

class TransformerBlock(nn.Module):
    """Standard pre-norm Transformer block."""

    def __init__(self, d_model, num_heads, mlp_ratio=4.0, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=attn_dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        mlp_hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_mask=None, is_causal=False):
        x_norm = self.norm1(x)
        # need_weights=False keeps nn.MultiheadAttention on its fused SDPA path.
        attn_out, _ = self.attn(
            x_norm, x_norm, x_norm,
            attn_mask=attn_mask,
            need_weights=False,
            is_causal=is_causal,
        )
        x = x + attn_out
        return x + self.mlp(self.norm2(x))


class SparseCrossAttention(nn.Module):
    """Cross-attention with a fixed boolean mask via scaled_dot_product_attention."""

    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, kv, attn_mask=None):
        bsz, n_query, _ = query.shape
        n_kv = kv.shape[1]
        q = self.q_proj(query).view(bsz, n_query, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        mask = (
            attn_mask.unsqueeze(0).unsqueeze(0).expand(bsz, self.num_heads, n_query, n_kv)
            if attn_mask is not None
            else None
        )
        # Always pass dropout_p=0.0 to SDPA: PyTorch can zero q/k gradients with boolean masks.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, n_query, self.d_model)
        return self.dropout(self.out_proj(out))


class V22HCFM(nn.Module):
    """HCFM Pathway Vision Transformer Encoder."""

    def __init__(
        self,
        patch_dim=PATCH_DIM,
        n_patches=N_PATCHES,
        grid_h=GRID_H,
        grid_w=GRID_W,
        d_model=768,
        decoder_dim=384,
        num_heads=12,
        encoder_depth=12,
        bottleneck_sa_depth=2,
        decoder_depth=2,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_dropout=0.1,
        n_roots=21,
        n_subtokens=172,
        phase2_mask_path=None,
        phase3_mask_path=None,
        use_bkg=True,
        bottleneck_mode="hierarchical",
        n_latents=256,
        perceiver_iters=3,
        hier_mask=True,
        hier_iters=1,
    ):
        super().__init__()
        self.patch_dim = patch_dim
        self.n_patches = n_patches
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.d_model = d_model
        self.decoder_dim = decoder_dim
        self.n_roots = n_roots
        self.n_subtokens = n_subtokens
        self.use_bkg = bool(use_bkg)
        self.bottleneck_mode = str(bottleneck_mode)
        self.n_latents = int(n_latents)
        self.perceiver_iters = int(perceiver_iters)
        self.hier_mask = bool(hier_mask)
        self.hier_iters = int(hier_iters)
        if self.bottleneck_mode == "perceiver":
            self.n_tokens = self.n_latents
        elif self.bottleneck_mode == "none":
            self.n_tokens = n_patches
        else:
            self.n_tokens = 1 + n_roots + n_subtokens

        decoder_num_heads = (
            num_heads
            if decoder_dim % num_heads == 0
            else max(h for h in range(1, num_heads + 1) if decoder_dim % h == 0)
        )

        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(n_patches, d_model))
        self.bkg_token = nn.Parameter(torch.zeros(1, d_model)) if self.use_bkg else None

        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, mlp_ratio=mlp_ratio, dropout=dropout, attn_dropout=attn_dropout)
            for _ in range(encoder_depth)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)

        if self.bottleneck_mode == "perceiver":
            self.latents = nn.Parameter(torch.zeros(self.n_latents, d_model))
        else:
            self.cls_token = nn.Parameter(torch.zeros(1, d_model))
            self.root_embed = nn.Parameter(torch.zeros(n_roots, d_model))
            self.subtoken_embed = nn.Parameter(torch.zeros(n_subtokens, d_model))

        self.bottleneck_cross_attn = SparseCrossAttention(d_model, num_heads, dropout=attn_dropout)
        self.bottleneck_cross_norm = nn.LayerNorm(d_model)
        self.bottleneck_sa_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, mlp_ratio=mlp_ratio, dropout=dropout, attn_dropout=attn_dropout)
            for _ in range(bottleneck_sa_depth)
        ])
        self.bottleneck_norm = nn.LayerNorm(d_model)

        self.bottleneck_to_decoder = (
            nn.Linear(d_model, decoder_dim) if decoder_dim != d_model else nn.Identity()
        )
        self.patch_query_embed = nn.Parameter(torch.zeros(n_patches, decoder_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(n_patches, decoder_dim))
        self.decoder_cross_attn = SparseCrossAttention(decoder_dim, decoder_num_heads, dropout=attn_dropout)
        self.decoder_cross_norm = nn.LayerNorm(decoder_dim)
        self.decoder_sa_blocks = nn.ModuleList([
            TransformerBlock(decoder_dim, decoder_num_heads, mlp_ratio=mlp_ratio, dropout=dropout, attn_dropout=attn_dropout)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_dim)

        mlp_hidden = int(decoder_dim * mlp_ratio)
        self.pred_head = nn.Sequential(
            nn.Linear(decoder_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, patch_dim),
        )

        self.register_buffer(
            "phase2_mask",
            torch.load(phase2_mask_path, weights_only=True) if phase2_mask_path is not None else None,
        )
        self.register_buffer(
            "phase3_mask",
            torch.load(phase3_mask_path, weights_only=True) if phase3_mask_path is not None else None,
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.bkg_token is not None:
            nn.init.trunc_normal_(self.bkg_token, std=0.02)
        if self.bottleneck_mode == "perceiver":
            nn.init.trunc_normal_(self.latents, std=0.02)
        else:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.root_embed, std=0.02)
            nn.init.trunc_normal_(self.subtoken_embed, std=0.02)
        nn.init.trunc_normal_(self.patch_query_embed, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        if hasattr(self.bottleneck_to_decoder, "weight"):
            nn.init.xavier_uniform_(self.bottleneck_to_decoder.weight)
            if self.bottleneck_to_decoder.bias is not None:
                nn.init.zeros_(self.bottleneck_to_decoder.bias)

        def _init_linear(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_init_linear)

    def forward(self, x, return_bottleneck=False):
        """Encode canvas [B, 1024, 154] to bottleneck or reconstruct patches."""
        query = self.encode_to_bottleneck(x)
        return query if return_bottleneck else self.decode_from_bottleneck(query)

    def encode_to_bottleneck(self, x):
        """Encode canvas [B, 1024, 154] to bottleneck [B, n_tokens, d_model]."""
        bsz = x.shape[0]
        x = self.patch_embed(x) + self.pos_embed.unsqueeze(0)
        if self.use_bkg:
            x = torch.cat([self.bkg_token.expand(bsz, 1, -1), x], dim=1)
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)

        kv = x[:, 1:, :] if self.use_bkg else x
        if self.bottleneck_mode == "none":
            return kv
        if self.bottleneck_mode == "perceiver":
            query = self.latents.unsqueeze(0).expand(bsz, -1, -1)
            iters, mask = self.perceiver_iters, None
        else:
            cls = self.cls_token.expand(bsz, 1, -1)
            roots = self.root_embed.unsqueeze(0).expand(bsz, -1, -1)
            subtokens = self.subtoken_embed.unsqueeze(0).expand(bsz, -1, -1)
            query = torch.cat([cls, roots, subtokens], dim=1)
            iters = self.hier_iters
            mask = self.phase2_mask if self.hier_mask else None

        for _ in range(iters):
            query = query + self.bottleneck_cross_norm(self.bottleneck_cross_attn(query, kv, attn_mask=mask))
            for block in self.bottleneck_sa_blocks:
                query = block(query)
        return self.bottleneck_norm(query)

    def decode_from_bottleneck(self, bottleneck):
        """Decode bottleneck [B, n_tokens, d_model] to [B, 1024, 154] reconstruction."""
        bsz = bottleneck.shape[0]
        bottleneck = self.bottleneck_to_decoder(bottleneck)
        patch_q = (self.patch_query_embed + self.decoder_pos_embed).unsqueeze(0).expand(bsz, -1, -1)
        patch_q = patch_q + self.decoder_cross_norm(
            self.decoder_cross_attn(patch_q, bottleneck, attn_mask=self.phase3_mask)
        )
        for block in self.decoder_sa_blocks:
            patch_q = block(patch_q)
        return self.pred_head(self.decoder_norm(patch_q))


def build_v22_hcfm(mask_dir, **kwargs):
    """Build V22HCFM encoder with precomputed Reactome attention masks."""
    mask_dir = Path(mask_dir)
    model_kwargs = {
        "phase2_mask_path": mask_dir / "phase2_mask.pt",
        "phase3_mask_path": mask_dir / "phase3_mask.pt",
    }
    model_kwargs.update(kwargs)
    return V22HCFM(**model_kwargs)


build_encoder = build_v22_hcfm


# --------------------------------------------------------------------------- #
# Footprint encoder, transport network, decoder & PAINT wrapper
# --------------------------------------------------------------------------- #

class FootprintEncoder(nn.Module):
    """Encode perturbation target pixels via 4D Fourier coordinates and set pooling."""

    def __init__(self, *, d_c: int = 384, n_fourier: int = 6) -> None:
        super().__init__()
        self.d_c = int(d_c)
        self.n_fourier = int(n_fourier)
        fdim = 4 * 2 * self.n_fourier
        self.coord_mlp = nn.Sequential(
            nn.Linear(fdim, d_c), nn.LayerNorm(d_c), nn.GELU(), nn.Linear(d_c, d_c))
        self.register_buffer("freqs", (2.0 ** torch.arange(self.n_fourier)).float() * math.pi)
        self.gene_pool = nn.Sequential(
            nn.LayerNorm(d_c * 3), nn.Linear(d_c * 3, d_c), nn.GELU(), nn.Linear(d_c, d_c))
        self.compose = nn.Sequential(
            nn.LayerNorm(d_c * 2), nn.Linear(d_c * 2, d_c), nn.GELU(), nn.Linear(d_c, d_c))
        self.out_norm = nn.LayerNorm(d_c)

    def _pixel_feats(self, slots: torch.Tensor) -> torch.Tensor:
        valid = slots >= 0
        safe = torch.where(valid, slots, torch.zeros_like(slots))
        patch = torch.div(safe, PATCH_DIM, rounding_mode="floor")
        within = safe % PATCH_DIM
        pr = (patch // GRID).float() / (GRID - 1)
        pc = (patch % GRID).float() / (GRID - 1)
        wr = (within // WCOLS).float() / (WROWS - 1)
        wc = (within % WCOLS).float() / (WCOLS - 1)
        coords = torch.stack([pr, pc, wr, wc], dim=-1)
        args = coords.unsqueeze(-1) * self.freqs.view(1, 1, 1, 1, -1)
        feats = torch.cat([args.sin(), args.cos()], dim=-1).flatten(-2)
        e = self.coord_mlp(feats) * valid.unsqueeze(-1).to(feats.dtype)

        cnt = valid.sum(-1, keepdim=True).clamp_min(1).to(e.dtype)
        e_sum = e.sum(-2)
        e_mean = e_sum / cnt
        e_max = e.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(-2).values
        e_max = torch.where(torch.isfinite(e_max), e_max, torch.zeros_like(e_max))
        return self.gene_pool(torch.cat([e_sum, e_mean, e_max], dim=-1))

    def forward(self, gene_slot_tensor: torch.Tensor, gene_slot_mask: torch.Tensor) -> torch.Tensor:
        f_g = self._pixel_feats(gene_slot_tensor.long())
        gv = gene_slot_mask.to(f_g.dtype).unsqueeze(-1)
        f_sum = (f_g * gv).sum(1)
        f_mean = f_sum / gv.sum(1).clamp_min(1)
        return self.out_norm(self.compose(torch.cat([f_sum, f_mean], dim=-1)))


class AdaLNBlock(nn.Module):
    """DiT-style adaptive-layernorm block modulated by condition vector c."""

    def __init__(self, *, dim: int, num_heads: int, context_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(context_dim, dim * 6))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(context).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1.unsqueeze(1) * attn
        h = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        return x + gate2.unsqueeze(1) * self.mlp(h)


class TransportNet(nn.Module):
    """Transport control bottleneck z0 conditioned on footprint c -> perturbed bottleneck z1."""

    def __init__(
        self,
        *,
        d_model: int = 768,
        d_z: int = 768,
        d_c: int = 384,
        depth: int = 2,
        heads: int = 8,
        n_tokens: int = 194,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_z))
        self.token_pos = nn.Parameter(torch.zeros(n_tokens, d_z))
        self.blocks = nn.ModuleList([
            AdaLNBlock(dim=d_z, num_heads=heads, context_dim=d_c, dropout=dropout)
            for _ in range(depth)
        ])
        self.token_shift = nn.Linear(d_c, d_z)
        self.norm = nn.LayerNorm(d_z)
        nn.init.trunc_normal_(self.token_pos, std=0.02)
        nn.init.zeros_(self.token_shift.weight)
        nn.init.zeros_(self.token_shift.bias)

    def forward(self, z0: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = self.proj(z0) + self.token_pos
        shift = self.token_shift(context).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, context)
            h = h + shift
        return self.norm(h)


class ChunkedGeneDecoder(nn.Module):
    """Per-gene decoder cross-attending FiLM-modulated gene queries to z1 in chunks."""

    def __init__(
        self,
        *,
        n_genes: int,
        latent_dim: int = 768,
        context_dim: int = 384,
        hidden_dim: int = 768,
        num_heads: int = 8,
        gene_chunk_size: int = 4096,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if latent_dim % num_heads != 0:
            raise ValueError("latent_dim must be divisible by num_heads")
        self.n_genes = int(n_genes)
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.head_dim = latent_dim // num_heads
        self.gene_chunk_size = int(gene_chunk_size)

        self.gene_embedding = nn.Embedding(self.n_genes, latent_dim)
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

    def _attend(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        bsz, n_query, _ = query.shape
        n_key = key.shape[1]
        q = self.q_proj(query).view(bsz, n_query, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, n_key, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key).view(bsz, n_key, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.out_proj(out.transpose(1, 2).contiguous().view(bsz, n_query, self.latent_dim))

    def forward(
        self,
        tokens: torch.Tensor,
        context: torch.Tensor,
        control_mean_gene: torch.Tensor,
    ) -> torch.Tensor:
        bsz = tokens.shape[0]
        key = self.token_norm(tokens)
        shift = self.context_shift(context).unsqueeze(1)
        scale = self.context_scale(context).unsqueeze(1)
        outs = []
        for start in range(0, self.n_genes, self.gene_chunk_size):
            end = min(self.n_genes, start + self.gene_chunk_size)
            ids = torch.arange(start, end, device=tokens.device)
            base_q = self.gene_embedding(ids).unsqueeze(0).expand(bsz, -1, -1)
            query = self.query_norm(base_q * (1.0 + scale) + shift)
            attn = self._attend(query, key)
            scalar = control_mean_gene[:, start:end].unsqueeze(-1).to(attn.dtype)
            outs.append(self.head(torch.cat([attn, query, scalar], dim=-1)).squeeze(-1))
        return torch.cat(outs, dim=1)


class PAINT(nn.Module):
    """Pathway encoder + footprint + latent transport + per-gene decoder."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        footprint: FootprintEncoder,
        transport: TransportNet,
        decoder: ChunkedGeneDecoder,
        n_tokens: int,
        grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.footprint = footprint
        self.transport = transport
        self.decoder = decoder
        self.n_tokens = int(n_tokens)
        self.grad_ckpt = bool(grad_ckpt)

    def encode(self, canvas: torch.Tensor) -> torch.Tensor:
        """Encode canvases [B, 1024, 154] -> pathway bottlenecks [B, n_tokens, d_model]."""
        def fn(x):
            return self.encoder.encode_to_bottleneck(x)[:, : self.n_tokens, :]

        if self.grad_ckpt and torch.is_grad_enabled():
            return checkpoint(fn, canvas, use_reentrant=False)
        return fn(canvas)

    def forward(
        self,
        *,
        z0: torch.Tensor,
        gene_slot_tensor: torch.Tensor,
        gene_slot_mask: torch.Tensor,
        control_mean_gene: torch.Tensor,
    ) -> dict:
        c = self.footprint(gene_slot_tensor, gene_slot_mask)
        z1 = self.transport(z0, c)
        delta = self.decoder(z1, c, control_mean_gene)
        return {"delta": delta, "z1": z1, "c": c}

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def build_paint(
    *,
    encoder_ckpt: str | Path | None = None,
    mask_dir: str | Path,
    n_genes: int = 20156,
    d_model: int = 768,
    d_z: int = 768,
    d_c: int = 384,
    num_heads: int = 12,
    encoder_depth: int = 12,
    transport_depth: int = 2,
    transport_heads: int = 8,
    decoder_hidden: int = 768,
    gene_chunk_size: int = 4096,
    dropout: float = 0.1,
    freeze_encoder: bool | None = None,
    grad_ckpt: bool = False,
    **encoder_kwargs,
) -> PAINT:
    """Build PAINT; randomly initializes the encoder by default (freeze if encoder_ckpt is given)."""
    if freeze_encoder is None:
        freeze_encoder = encoder_ckpt is not None
    encoder = build_encoder(
        mask_dir=mask_dir,
        d_model=d_model,
        decoder_dim=384,
        num_heads=num_heads,
        encoder_depth=encoder_depth,
        bottleneck_sa_depth=2,
        decoder_depth=2,
        **encoder_kwargs,
    )
    if encoder_ckpt is not None:
        state = torch.load(encoder_ckpt, map_location="cpu", weights_only=False)
        state = state["model"] if isinstance(state, dict) and "model" in state else state
        if any(str(k).startswith("_orig_mod.") for k in state):
            state = {str(k).replace("_orig_mod.", ""): v for k, v in state.items()}
        encoder.load_state_dict(state, strict=True)
    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False

    n_tokens = int(encoder.n_tokens)
    return PAINT(
        encoder=encoder,
        footprint=FootprintEncoder(d_c=d_c),
        transport=TransportNet(
            d_model=d_model,
            d_z=d_z,
            d_c=d_c,
            depth=transport_depth,
            heads=transport_heads,
            n_tokens=n_tokens,
            dropout=dropout,
        ),
        decoder=ChunkedGeneDecoder(
            n_genes=n_genes,
            latent_dim=d_z,
            context_dim=d_c,
            hidden_dim=decoder_hidden,
            num_heads=transport_heads,
            gene_chunk_size=gene_chunk_size,
            dropout=dropout,
        ),
        n_tokens=n_tokens,
        grad_ckpt=grad_ckpt,
    )


# --------------------------------------------------------------------------- #
# Population objective (five-term w100 + fg_w1 loss)
# --------------------------------------------------------------------------- #

def topk_abs_mask(target: torch.Tensor, k: int) -> torch.Tensor:
    """[B, G] -> bool mask of the k largest-|value| genes per row."""
    batch, n_genes = target.shape
    k = min(max(int(k), 1), int(n_genes))
    idx = torch.topk(target.abs(), k=k, dim=1).indices
    mask = torch.zeros(batch, n_genes, dtype=torch.bool, device=target.device)
    return mask.scatter_(1, idx, True)


def weighted_pearson(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-row weighted Pearson over the full genome, averaged over rows (w >= 0)."""
    weight_sum = w.sum(1).clamp_min(eps)
    xm = (w * x).sum(1) / weight_sum
    ym = (w * y).sum(1) / weight_sum
    xc = x - xm.unsqueeze(1)
    yc = y - ym.unsqueeze(1)
    cov = (w * xc * yc).sum(1)
    vx = (w * xc * xc).sum(1)
    vy = (w * yc * yc).sum(1)
    return (cov / torch.sqrt((vx + eps) * (vy + eps))).mean()


def _target_weighted(elem: torch.Tensor, target: torch.Tensor, cfg: LossConfig) -> torch.Tensor:
    """Elementwise loss reweighted by |target|."""
    w = target.abs().clamp_min(0.0)
    if float(cfg.target_weight_power) != 1.0:
        w = w.pow(float(cfg.target_weight_power))
    w = (w / w.mean(dim=1, keepdim=True).clamp_min(1e-6)).clamp(max=float(cfg.target_weight_max))
    return (elem * w).mean()


def _direction_full_genome(pred: torch.Tensor, target: torch.Tensor, margin: float) -> torch.Tensor:
    """Hinge on sign agreement across every gene."""
    return F.relu(float(margin) - pred * torch.sign(target)).mean()


def batch_recall_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> torch.Tensor:
    """Overlap of predicted and true top-k genes per row, averaged."""
    k = min(max(int(k), 1), int(pred.shape[1]))
    pred_idx = torch.topk(pred.abs(), k=k, dim=1).indices
    target_idx = torch.topk(target.abs(), k=k, dim=1).indices
    hit = torch.zeros_like(pred, dtype=torch.bool).scatter(1, target_idx, True)
    return hit.gather(1, pred_idx).to(pred.dtype).sum(1).div(k).mean()


def population_loss(
    pred_delta: torch.Tensor,
    target_delta: torch.Tensor,
    cfg: LossConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute five-term w100 + fg_w1 objective -> (loss, detached parts)."""
    elem = F.huber_loss(pred_delta, target_delta, reduction="none", delta=float(cfg.huber_delta))
    top_k = topk_abs_mask(target_delta, cfg.top_k)

    w300 = torch.where(top_k, torch.full_like(target_delta, float(cfg.top300_weight)), torch.ones_like(target_delta))
    w300 = w300 / w300.mean(dim=1, keepdim=True).clamp_min(1e-6)

    pcc = weighted_pearson(pred_delta, target_delta, w300)
    mag_top = (elem * w300).mean()
    loss = (
        cfg.w_mag_global * elem.mean()
        + cfg.w_mag_weighted * _target_weighted(elem, target_delta, cfg)
        + cfg.w_mag_top300 * mag_top
        + cfg.w_pcc_top300 * (1.0 - pcc)
        + cfg.w_direction * _direction_full_genome(pred_delta, target_delta, cfg.direction_margin)
    )
    parts = {
        "loss_total": loss.detach(),
        "pcc_top300": pcc.detach(),
        "train_recall@20": batch_recall_at_k(pred_delta.detach(), target_delta.detach(), 20),
    }
    return loss, parts


__all__ = [
    "CANVAS_H",
    "CANVAS_W",
    "GRID",
    "GRID_H",
    "GRID_W",
    "PATCH_H",
    "PATCH_W",
    "WROWS",
    "WCOLS",
    "N_PATCHES",
    "PATCH_DIM",
    "INDEX_LAYOUT",
    "LossConfig",
    "ensure_patch_major_pixels",
    "gene_to_canvas",
    "canvas_to_gene",
    "TransformerBlock",
    "SparseCrossAttention",
    "V22HCFM",
    "build_v22_hcfm",
    "build_encoder",
    "FootprintEncoder",
    "AdaLNBlock",
    "TransportNet",
    "ChunkedGeneDecoder",
    "PAINT",
    "build_paint",
    "topk_abs_mask",
    "weighted_pearson",
    "batch_recall_at_k",
    "_target_weighted",
    "population_loss",
]
