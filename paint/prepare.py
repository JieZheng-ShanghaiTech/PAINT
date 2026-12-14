"""Data preparation and online condition dataset for PAINT.

Consolidates:
  - Reactome + GENCODE rectangular 14x11 canvas layout generation (canvas-map)
  - Hierarchical Perceiver attention mask builder (masks)
  - Patch-major 14x11 gene/pixel index tables and sparse aggregation matrix (indices)
  - One-command 3-stage canvas asset pipeline (canvas)
  - Raw h5ad -> CSR memory-mapped store + Welch-t BH-FDR DEG stats (perturbation)
  - Online sparse mmap condition dataset and dataloader collator

CLI:
    python -m paint.prepare canvas --sources <dir> --out <dir>
    python -m paint.prepare perturbation --h5ad <file> --output-dir <dir> ...
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy import stats as scipy_stats
from torch.utils.data import Dataset

from .config import (
    CANVAS_H,
    CANVAS_W,
    CONTROL_TOKENS,
    GRID_H,
    GRID_W,
    INDEX_LAYOUT,
    N_PATCHES,
    N_PIXELS,
    PATCH_DIM,
    PATCH_H,
    PATCH_W,
    PERTURB_TYPE_TO_ID,
    V3_DATASET_PRESETS,
)
from .model import ensure_patch_major_pixels


V22_KEEP_GENE_TYPES = ["protein_coding", "lncRNA", "miRNA", "snoRNA", "snRNA"]
GENE_TYPE_PRIORITY = {gene_type: idx for idx, gene_type in enumerate(V22_KEEP_GENE_TYPES)}
BACKGROUND_ID = "BACKGROUND"
BACKGROUND_ROOT_NAME = "Background / Reserve"
PATCH_MARKER_GENE = "__PATCH_MARKER__"

ROOT_REMAP = {
    "Muscle contraction": "Physiological Processes",
    "Reproduction": "Physiological Processes",
    "Digestion and absorption": "Physiological Processes",
    "Drug ADME": "Metabolism",
    "Background / Reserve": None,
}

REQUIRED_CANVAS_SOURCES = [
    "gencode_v47.gtf.gz",
    "ReactomePathways.txt",
    "ReactomePathwaysRelation.txt",
    "ReactomePathways.gmt",
    "hcb_merge_v1_23reactome.json",
]

PREP_CONTROL_TOKENS = CONTROL_TOKENS | {
    "negctrl",
    "no_site",
    "one_non-gene_site",
    "one_non_genesite",
}

_GENEPT_INV_RENAME = {
    "KIAA1804": "MAP3K21", "C3ORF72": "FOXL2NB", "RHOXF2BB": "RHOXF2B", "ELMSAN1": "MIDEAS",
    "C19ORF26": "CBARP", "AARS": "AARS1", "CCDC84": "CENATAC", "CD3EAP": "POLR1G", "DARS": "DARS1",
    "EPRS": "EPRS1", "HARS": "HARS1", "IARS": "IARS1", "KARS": "KARS1", "LARS": "LARS1", "MARS": "MARS1",
    "QARS": "QARS1", "RARS": "RARS1", "SARS": "SARS1", "TARS": "TARS1", "TWISTNB": "POLR1F", "VARS": "VARS1",
    "ZNRD1": "POLR1H", "AC118549.1": "ZZZ3", "CARS": "CARS1", "SRPR": "SRPRA", "SLMO2": "PRELID3B",
}


# --------------------------------------------------------------------------- #
# Shared Reactome hierarchy & gene symbol helpers
# --------------------------------------------------------------------------- #

def _canonicalize_gene(label: str) -> str:
    """Recover a canonical gene symbol from guide/plasmid annotations."""
    gene = str(label).strip()
    gene = re.sub(r"^sg(?=[A-Z0-9])", "", gene)
    gene = re.sub(r"\(.*?\)", "", gene).strip()
    for pattern in (r"_p[A-Za-z]+\d+$", r"-p[A-Za-z]+\d+$", r"_g\d+$", r"-g\d+$", r"[-_]\d+$"):
        gene = re.sub(pattern, "", gene)
    return gene.strip()


def load_reactome_hierarchy(pathways_path, relations_path):
    """Load human Reactome pathway IDs, adjacency list, names, and root IDs."""
    meta = pd.read_csv(pathways_path, sep="\t", header=None, names=["id", "name", "species"])
    human_ids = set(meta[meta["species"] == "Homo sapiens"]["id"])
    id_to_name = dict(zip(meta["id"], meta["name"]))

    relations = pd.read_csv(relations_path, sep="\t", header=None, names=["parent", "child"])
    adjacency = {pid: [] for pid in human_ids}
    child_ids = set()
    for _, row in relations.iterrows():
        parent, child = row["parent"], row["child"]
        if parent in human_ids and child in human_ids:
            adjacency[parent].append(child)
            child_ids.add(child)
    for parent in adjacency:
        adjacency[parent].sort()

    roots = sorted(pid for pid in human_ids if pid not in child_ids)
    return roots, adjacency, id_to_name


def build_leaf_to_root_child_map(pathways_path, relations_path):
    """Map (root_name, descendant_name) -> direct top-level child pathway name."""
    roots, adjacency, id_to_name = load_reactome_hierarchy(pathways_path, relations_path)
    leaf_to_child = {}
    for root_id in roots:
        root_name = id_to_name[root_id]
        leaf_to_child[(root_name, root_name)] = root_name
        for child_id in adjacency.get(root_id, []):
            child_name = id_to_name[child_id]
            stack, visited = [child_id], set()
            while stack:
                node_id = stack.pop()
                if node_id in visited:
                    continue
                visited.add(node_id)
                leaf_to_child[(root_name, id_to_name[node_id])] = child_name
                stack.extend(reversed(adjacency.get(node_id, [])))
    return leaf_to_child


# --------------------------------------------------------------------------- #
# Step 1: Canvas layout generation (GENCODE + Reactome -> 448x352 CSV)
# --------------------------------------------------------------------------- #

def get_chrom_rank(chrom):
    chrom = str(chrom).replace("chr", "")
    ranks = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return ranks[chrom] if chrom in ranks else (int(chrom) if chrom.isdigit() else 99)


def get_raster_coords(num_units, width, height):
    """Row-major grid coordinates truncated to num_units."""
    coords = []
    for y in range(height):
        for x in range(width):
            coords.append((x, y))
            if len(coords) >= num_units:
                return coords
    return coords


def patch_raster_pixels(patch_coord, patch_w, patch_h):
    """All (x, y) pixel coordinates in patch_coord in row-major order."""
    px, py = patch_coord
    x0, y0 = px * patch_w, py * patch_h
    return [(x0 + lx, y0 + ly) for ly in range(patch_h) for lx in range(patch_w)]


def split_patch_grid(data_list, x, y, w, h):
    """Recursively binary-split a w x h patch grid into size-matched rectangles."""
    if not data_list:
        return []
    total = sum(d["num_patches"] for d in data_list)
    if total > w * h:
        raise ValueError(f"Total patches {total} exceed area {w}x{h}")
    if len(data_list) == 1:
        return [{**data_list[0], "px": x, "py": y, "pw": w, "ph": h}]

    if w <= 2:
        min_height = sum(max(1, int(np.ceil(d["num_patches"] / w))) for d in data_list)
        if min_height <= h:
            blocks, y_cursor = [], y
            for d in data_list:
                dh = max(1, int(np.ceil(d["num_patches"] / w)))
                blocks.append({**d, "px": x, "py": y_cursor, "pw": w, "ph": dh})
                y_cursor += dh
            return blocks

    if h <= 2:
        min_width = sum(max(1, int(np.ceil(d["num_patches"] / h))) for d in data_list)
        if min_width <= w:
            blocks, x_cursor = [], x
            for d in data_list:
                dw = max(1, int(np.ceil(d["num_patches"] / h)))
                blocks.append({**d, "px": x_cursor, "py": y, "pw": dw, "ph": h})
                x_cursor += dw
            return blocks

    orientation_rank = ["v", "h"] if w >= h else ["h", "v"]
    candidates = []
    for split_idx in range(1, len(data_list)):
        d1, d2 = data_list[:split_idx], data_list[split_idx:]
        s1 = sum(d["num_patches"] for d in d1)
        s2 = total - s1
        for orientation in orientation_rank:
            span_a, span_b = (w, h) if orientation == "v" else (h, w)
            if span_a <= 1 or span_b <= 0:
                continue
            min_cut = int(np.ceil(s1 / span_b))
            max_cut = span_a - int(np.ceil(s2 / span_b))
            if min_cut > max_cut:
                continue
            target = int(round(span_a * s1 / total)) if total else span_a // 2
            for cut in sorted({min_cut, target, max_cut}):
                if cut < min_cut or cut > max_cut:
                    continue
                left_slack = cut * span_b - s1
                right_slack = (span_a - cut) * span_b - s2
                score = (
                    max(left_slack / max(len(d1), 1), right_slack / max(len(d2), 1)),
                    max(left_slack, right_slack),
                    abs(cut / span_a - (s1 / total if total else 0.5)),
                    orientation_rank.index(orientation),
                    abs(len(d1) - len(d2)),
                )
                candidates.append((score, orientation, cut, d1, d2))

    if not candidates:
        raise ValueError(f"No feasible split for area {w}x{h} with {[d['num_patches'] for d in data_list]}")

    candidates.sort()
    last_error = None
    for _, orientation, cut, d1, d2 in candidates:
        try:
            if orientation == "v":
                return split_patch_grid(d1, x, y, cut, h) + split_patch_grid(d2, x + cut, y, w - cut, h)
            return split_patch_grid(d1, x, y, w, cut) + split_patch_grid(d2, x, y + cut, w, h - cut)
        except ValueError as error:
            last_error = error
    raise ValueError(f"cannot recursively split area {w}x{h}") from last_error


def load_gencode_gene_universe(gtf_path, keep_gene_types):
    """Extract gene coordinates and biotypes from a GENCODE GTF.gz file."""
    patt_gene = re.compile(r'gene_name "([^"]+)"')
    patt_type = re.compile(r'gene_type "([^"]+)"')
    gene_meta = {}
    raw_type_counts = Counter()

    with gzip.open(gtf_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = parts[8]
            match_gene, match_type = patt_gene.search(attrs), patt_type.search(attrs)
            if not match_gene or not match_type:
                continue
            gene, gene_type = match_gene.group(1), match_type.group(1)
            if gene_type not in keep_gene_types:
                continue
            raw_type_counts[gene_type] += 1
            chrom, start = parts[0], int(parts[3])
            candidate = {
                "gene_type": gene_type,
                "chrom": chrom,
                "start": start,
                "sort_key": (GENE_TYPE_PRIORITY[gene_type], get_chrom_rank(chrom), start, gene),
            }
            existing = gene_meta.get(gene)
            if existing is None or candidate["sort_key"] < existing["sort_key"]:
                gene_meta[gene] = candidate

    gene_sorter = {g: (get_chrom_rank(m["chrom"]), m["start"], g) for g, m in gene_meta.items()}
    gene_type_by_gene = {g: m["gene_type"] for g, m in gene_meta.items()}
    return gene_sorter, gene_type_by_gene, raw_type_counts, Counter(gene_type_by_gene.values())


def load_reactome(root_txt, relation_txt, gmt_path, available_genes, gene_sorter):
    """Load human Reactome roots, hierarchy, and chromosome-sorted GMT gene sets."""
    roots, adj, id_to_name = load_reactome_hierarchy(root_txt, relation_txt)
    human_ids = set(adj.keys())
    pathway_to_genes = {}
    with open(gmt_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            pathway_id = parts[1]
            if pathway_id not in human_ids:
                continue
            genes = [gene for gene in parts[2:] if gene in available_genes]
            if genes:
                pathway_to_genes[pathway_id] = sorted(
                    genes, key=lambda gene: gene_sorter.get(gene, (99, 0, gene))
                )
    return roots, adj, id_to_name, pathway_to_genes


def build_root_payloads(roots, adj, id_to_name, pathway_to_genes):
    """Walk Reactome hierarchy per root and collect leaf gene occurrences."""
    root_payloads = []
    gene_to_occurrences = defaultdict(list)

    for root_id in roots:
        leaf_entries, visited, dfs_rank = [], set(), 0

        def dfs(node):
            nonlocal dfs_rank
            if node in visited:
                return
            visited.add(node)
            genes = pathway_to_genes.get(node, [])
            if genes:
                pname = id_to_name.get(node, node)
                leaf_entries.append({
                    "pathway_id": node, "pathway_name": pname,
                    "genes": genes, "pathway_size": len(genes), "dfs_rank": dfs_rank,
                })
                for gene in genes:
                    gene_to_occurrences[gene].append({
                        "root_id": root_id, "root_name": id_to_name.get(root_id, root_id),
                        "pathway_id": node, "pathway_name": pname,
                        "pathway_size": len(genes), "dfs_rank": dfs_rank,
                    })
                dfs_rank += 1
            for child in adj.get(node, []):
                dfs(child)

        dfs(root_id)
        if leaf_entries:
            root_gene_set = {g for entry in leaf_entries for g in entry["genes"]}
            root_payloads.append({
                "id": root_id, "name": id_to_name.get(root_id, root_id),
                "leaf_entries": leaf_entries, "gene_set": root_gene_set,
            })
    return root_payloads, gene_to_occurrences


def select_occurrences(occurrences):
    """Order a gene's pathway occurrences and tag copy 0 as primary vs shadow."""
    grouped = defaultdict(list)
    for item in occurrences:
        grouped[item["root_id"]].append(item)
    for items in grouped.values():
        items.sort(key=lambda item: (item["pathway_size"], item["dfs_rank"], item["pathway_id"]))
    selected = []
    for root_id in sorted(grouped, key=lambda rid: (grouped[rid][0]["pathway_size"], grouped[rid][0]["dfs_rank"], rid)):
        selected.extend(grouped[root_id])
    return [
        {**item, "slot_type": "primary" if idx == 0 else "shadow", "copy_index": idx}
        for idx, item in enumerate(selected)
    ]


def build_root_slot_payloads(
    available_genes, gene_sorter, gene_type_by_gene, root_payloads, gene_to_occurrences, pixels_per_patch
):
    """Allocate gene copy slots across Reactome root modules and non-pathway banks."""
    leaf_slot_map = defaultdict(list)
    for gene in sorted(available_genes, key=lambda item: gene_sorter.get(item, (99, 0, item))):
        gene_type = gene_type_by_gene[gene]
        occurrences = gene_to_occurrences.get(gene, [])
        if not occurrences:
            bank_name = f"Non-pathway {gene_type}"
            leaf_slot_map[(bank_name, bank_name)].append(
                {"gene": gene, "gene_type": gene_type, "slot_type": "primary", "copy_index": 0}
            )
            continue
        for item in select_occurrences(occurrences):
            leaf_slot_map[(item["root_id"], item["pathway_id"])].append({
                "gene": gene, "gene_type": gene_type,
                "slot_type": item["slot_type"], "copy_index": item["copy_index"],
            })

    root_payload_by_id = {item["id"]: item for item in root_payloads}
    result = []
    for root_id, payload in root_payload_by_id.items():
        ordered_leafs, total_slots = [], 0
        for leaf in payload["leaf_entries"]:
            slots = leaf_slot_map.get((root_id, leaf["pathway_id"]), [])
            if slots:
                ordered_leafs.append({
                    "pathway_id": leaf["pathway_id"], "pathway_name": leaf["pathway_name"],
                    "dfs_rank": leaf["dfs_rank"], "slots": slots,
                })
                total_slots += len(slots)
        if ordered_leafs:
            result.append({
                "id": root_id, "name": payload["name"], "leaf_payloads": ordered_leafs,
                "gene_set": payload["gene_set"], "slot_count": total_slots,
                "num_patches": int(np.ceil(total_slots / pixels_per_patch)), "category": "reactome",
            })

    for gene_type in V22_KEEP_GENE_TYPES:
        bank_name = f"Non-pathway {gene_type}"
        slots = leaf_slot_map.get((bank_name, bank_name), [])
        if slots:
            result.append({
                "id": bank_name, "name": bank_name,
                "leaf_payloads": [{"pathway_id": bank_name, "pathway_name": bank_name, "dfs_rank": 0, "slots": slots}],
                "gene_set": {item["gene"] for item in slots}, "slot_count": len(slots),
                "num_patches": int(np.ceil(len(slots) / pixels_per_patch)), "category": "bank",
            })

    result.sort(key=lambda x: x["num_patches"], reverse=True)
    return result


def block_patch_coords(block):
    coords = get_raster_coords(block["pw"] * block["ph"], block["pw"], block["ph"])
    return [(block["px"] + x, block["py"] + y) for x, y in coords]


def assign_layout(root_slot_payloads, grid_w, grid_h, patch_w, patch_h):
    """Assign rectangular patch blocks to each module and map leaf slots to pixels."""
    ordered = [{**p, "leaf_payloads": [dict(leaf) for leaf in p["leaf_payloads"]]} for p in root_slot_payloads]
    total_requested = sum(item["num_patches"] for item in ordered)
    content_h = grid_h - 1
    content_area = grid_w * content_h
    if total_requested > grid_w * grid_h or total_requested > content_area:
        raise ValueError(f"modules need {total_requested} patches but content area is {content_area}")

    root_blocks = split_patch_grid(ordered, 0, 0, grid_w, content_h)
    block_by_root = {item["id"]: item for item in root_blocks}
    bg_payload = {
        "id": BACKGROUND_ID, "name": BACKGROUND_ROOT_NAME, "leaf_payloads": [],
        "gene_set": set(), "slot_count": 0, "num_patches": grid_w, "category": "background",
        "block": {"px": 0, "py": content_h, "pw": grid_w, "ph": 1},
    }

    for payload in ordered:
        block = block_by_root[payload["id"]]
        patch_sequence = [
            (block["px"] + x, block["py"] + y)
            for x, y in get_raster_coords(payload["num_patches"], block["pw"], block["ph"])
        ]
        pixel_sequence = [pxy for coord in patch_sequence for pxy in patch_raster_pixels(coord, patch_w, patch_h)]
        if len(pixel_sequence) < payload["slot_count"]:
            raise ValueError(f"root {payload['name']} needs {payload['slot_count']} pixels, got {len(pixel_sequence)}")
        cursor = 0
        for leaf in payload["leaf_payloads"]:
            leaf_pixels = len(leaf["slots"])
            leaf["pixel_run"] = pixel_sequence[cursor: cursor + leaf_pixels]
            cursor += leaf_pixels
        payload["block"] = block
        payload["patch_run"] = patch_sequence
        payload["pixel_capacity"] = len(pixel_sequence)

    ordered.append(bg_payload)
    return ordered


def build_patch_marker_rows(root_layouts, patch_w, patch_h, grid_w, grid_h):
    patch_to_root, bg_root = {}, None
    for root in root_layouts:
        if root["id"] == BACKGROUND_ID:
            bg_root = root
            continue
        for coord in block_patch_coords(root["block"]):
            patch_to_root[coord] = root
    if bg_root is not None:
        for coord in block_patch_coords(bg_root["block"]):
            patch_to_root[coord] = bg_root

    rows = []
    for py in range(grid_h):
        for px in range(grid_w):
            root = patch_to_root.get((px, py), bg_root)
            if root is None:
                continue
            rows.append({
                "gene": PATCH_MARKER_GENE, "gene_type": "__meta__",
                "x": int(px * patch_w), "y": int(py * patch_h),
                "root_name": root["name"], "pathway_name": root["name"],
                "slot_type": "patch_marker", "copy_index": -1,
                "row_kind": "patch_marker", "exp": np.nan,
            })
    return rows


def emit_mapping_rows(root_layouts, gene_to_exp, patch_w, patch_h, grid_w, grid_h):
    rows = []
    for root in root_layouts:
        if root["id"] == BACKGROUND_ID:
            continue
        for leaf in root["leaf_payloads"]:
            if len(leaf["pixel_run"]) < len(leaf["slots"]):
                raise ValueError(f"pathway {leaf['pathway_name']} underallocated pixels")
            for slot, (x, y) in zip(leaf["slots"], leaf["pixel_run"]):
                rows.append({
                    "gene": slot["gene"], "gene_type": slot["gene_type"],
                    "x": int(x), "y": int(y),
                    "root_name": root["name"], "pathway_name": leaf["pathway_name"],
                    "slot_type": slot["slot_type"], "copy_index": int(slot["copy_index"]),
                    "row_kind": "gene", "exp": float(gene_to_exp.get(slot["gene"], 0.0)),
                })
    rows.extend(build_patch_marker_rows(root_layouts, patch_w, patch_h, grid_w, grid_h))
    return pd.DataFrame(rows)


def load_single_cell_expression(h5ad_path, cell_index):
    import scanpy as sc  # optional preview only
    adata = sc.read_h5ad(h5ad_path)
    if cell_index < 0 or cell_index >= adata.n_obs:
        raise ValueError(f"cell_index={cell_index} out of range for {adata.n_obs} cells")
    expr = adata.X[cell_index].toarray().flatten() if hasattr(adata.X, "toarray") else np.asarray(adata.X[cell_index]).flatten()
    total = expr.sum()
    expr = np.log1p(expr * 10000 / total) if total > 0 else expr
    return adata.obs_names[cell_index], dict(zip(map(str, adata.var_names), expr))


def visualize_single_cell(df, root_layouts, img_w, img_h, patch_w, patch_h, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    gene_df = df[df["row_kind"] == "gene"] if "row_kind" in df.columns else df
    occupied = {c for root in root_layouts if root["id"] != BACKGROUND_ID for c in block_patch_coords(root["block"])}
    bg_mask = np.zeros((img_h, img_w), dtype=bool)
    for py in range(img_h // patch_h):
        for px in range(img_w // patch_w):
            if (px, py) not in occupied:
                for x, y in patch_raster_pixels((px, py), patch_w, patch_h):
                    if 0 <= x < img_w and 0 <= y < img_h:
                        bg_mask[y, x] = True

    canvas = np.full((img_h, img_w), np.nan)
    canvas[gene_df["y"], gene_df["x"]] = gene_df["exp"]
    plt.figure(figsize=(14, 18))
    ax = plt.gca()
    bg_canvas = np.full((img_h, img_w), np.nan)
    bg_canvas[bg_mask] = 0.0
    ax.imshow(bg_canvas, cmap=plt.cm.colors.ListedColormap(["#808080"]), vmin=0, vmax=1, interpolation="nearest", zorder=0)

    cmap = plt.cm.magma.copy()
    cmap.set_bad("#E5E5E5")
    vmax = np.percentile(gene_df["exp"], 99.5) if len(gene_df) else 0.0
    im = ax.imshow(canvas, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest", zorder=1)
    for root in root_layouts:
        block = root["block"]
        xmin, ymin = block["px"] * patch_w, block["py"] * patch_h
        ax.add_patch(patches.Rectangle(
            (xmin - 0.5, ymin - 0.5), block["pw"] * patch_w, block["ph"] * patch_h,
            edgecolor="red", facecolor="none", linewidth=2.0, alpha=0.9, zorder=3,
        ))
        ax.text(
            xmin + 2, ymin + 6, root["name"], fontsize=5, fontweight="bold", color="black",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1), zorder=4,
        )
    ax.set_title(title, fontsize=14, pad=14)
    ax.axis("off")
    plt.colorbar(im, label="log1p(CPM normalized)", fraction=0.046, pad=0.04)
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_canvas_map(
    *,
    gtf_path,
    pathways_path,
    relations_path,
    gmt_path,
    mapping_out,
    h5ad_path=None,
    viz_out=None,
    img_w=CANVAS_W,
    img_h=CANVAS_H,
    patch_w=PATCH_W,
    patch_h=PATCH_H,
    cell_index=0,
):
    """Build the rectangular pathway canvas mapping CSV (and optional preview PNG)."""
    if img_w % patch_w != 0 or img_h % patch_h != 0:
        raise ValueError(f"Image size {img_w}x{img_h} must be divisible by patch {patch_w}x{patch_h}")
    grid_w, grid_h = img_w // patch_w, img_h // patch_h
    pixels_per_patch = patch_w * patch_h

    print(f"--- Rect Map | {img_w}x{img_h} | patch {patch_w}x{patch_h} | grid {grid_w}x{grid_h} ---")
    gene_sorter, gene_type_by_gene, _, unique_type_counts = load_gencode_gene_universe(gtf_path, V22_KEEP_GENE_TYPES)
    all_genes = set(gene_sorter)
    print(f"GENCODE loaded: {len(all_genes)} genes | types: {dict(unique_type_counts)}")

    roots, adj, id_to_name, pathway_to_genes = load_reactome(pathways_path, relations_path, gmt_path, all_genes, gene_sorter)
    root_payloads, gene_to_occurrences = build_root_payloads(roots, adj, id_to_name, pathway_to_genes)

    pc_genes = {g for g in all_genes if gene_type_by_gene[g] == "protein_coding"}
    v22_genes = pc_genes | set(gene_to_occurrences.keys())
    v22_gene_type = {g: gene_type_by_gene[g] for g in v22_genes}
    print(f"Gene universe: {len(v22_genes)} ({len(pc_genes)} coding + {len(v22_genes - pc_genes)} pathway non-coding)")

    root_slot_payloads = build_root_slot_payloads(
        v22_genes, gene_sorter, v22_gene_type, root_payloads, gene_to_occurrences, pixels_per_patch
    )
    root_layouts = assign_layout(root_slot_payloads, grid_w, grid_h, patch_w, patch_h)
    cell_name, gene_to_exp = load_single_cell_expression(h5ad_path, cell_index) if h5ad_path else ("<none>", {})
    df = emit_mapping_rows(root_layouts, gene_to_exp, patch_w, patch_h, grid_w, grid_h)

    gene_rows = df[df["row_kind"] == "gene"]
    patch_rows = df[df["row_kind"] == "patch_marker"]
    expected_slots = sum(item["slot_count"] for item in root_slot_payloads)
    if len(gene_rows) != expected_slots or len(patch_rows) != grid_w * grid_h:
        raise ValueError("Slot or patch marker count mismatch when emitting canvas mapping")

    mapping_path = Path(mapping_out)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(mapping_path, index=False)
    if viz_out and h5ad_path:
        title = f"Rect | {img_w}x{img_h} | patch {patch_w}x{patch_h} | cell {cell_name}"
        visualize_single_cell(df, root_layouts, img_w, img_h, patch_w, patch_h, viz_out, title)
    print(f"Saved mapping ({gene_rows['gene'].nunique()} unique genes, {len(gene_rows)} copies) -> {mapping_path}")
    return df


# --------------------------------------------------------------------------- #
# Step 2: Attention mask construction
# --------------------------------------------------------------------------- #

def split_subtoken_patch_bins(root_name, subtoken_base_name, patch_indices, max_patches_per_subtoken):
    if max_patches_per_subtoken <= 0:
        raise ValueError("max_patches_per_subtoken must be positive")
    ordered = sorted(int(p) for p in patch_indices)
    bins = [ordered[i:i + max_patches_per_subtoken] for i in range(0, len(ordered), max_patches_per_subtoken)]
    multi = len(bins) > 1
    return [
        {
            "root_name": root_name,
            "subtoken_name": f"{root_name} :: {subtoken_base_name}{'#' + str(idx) if multi else ''}",
            "patch_indices": pbin,
            "patch_count": len(pbin),
        }
        for idx, pbin in enumerate(bins, start=1)
    ]


def _dominant_patch_metadata(gene_df, patch_idx):
    patch_genes = gene_df[gene_df["patch_idx"] == patch_idx]
    if patch_genes.empty:
        return None, None
    root_name = patch_genes["root_name"].astype(str).value_counts().idxmax()
    root_genes = patch_genes[patch_genes["root_name"].astype(str) == root_name]
    pathway_name = root_genes["pathway_name"].astype(str).value_counts().idxmax()
    return root_name, pathway_name


def _normalize_patch_rows_rect(mapping_df):
    """Patch index on the 32x32 grid of 14x11 (H x W) patches."""
    if "row_kind" in mapping_df.columns:
        gene_df = mapping_df[mapping_df["row_kind"] == "gene"].copy()
        patch_df = mapping_df[mapping_df["row_kind"] == "patch_marker"].copy()
    else:
        gene_df, patch_df = mapping_df.copy(), pd.DataFrame()
    gene_df["patch_idx"] = (gene_df["y"] // PATCH_H) * GRID_W + (gene_df["x"] // PATCH_W)
    if not patch_df.empty:
        patch_df["patch_idx"] = (patch_df["y"] // PATCH_H) * GRID_W + (patch_df["x"] // PATCH_W)
    return gene_df, patch_df


def build_patch_metadata(mapping_path, hcb_merge_map, reactome_pathways_path, reactome_relations_path):
    """Assign each patch to its Reactome root token and subtoken."""
    mapping_df = pd.read_csv(mapping_path)
    hcb_merge_map = hcb_merge_map or {}
    leaf_to_child = (
        build_leaf_to_root_child_map(reactome_pathways_path, reactome_relations_path)
        if reactome_pathways_path and reactome_relations_path
        else {}
    )
    gene_df, patch_df = _normalize_patch_rows_rect(mapping_df)

    def _record_for_patch(patch_idx, original_root_hint=None):
        if original_root_hint == BACKGROUND_ROOT_NAME:
            return {
                "patch_idx": patch_idx, "root_name": BACKGROUND_ROOT_NAME,
                "original_root_name": BACKGROUND_ROOT_NAME, "pathway_name": BACKGROUND_ROOT_NAME,
                "base_subtoken_name": BACKGROUND_ROOT_NAME, "category": "background",
            }
        dom_root, dom_pathway = _dominant_patch_metadata(gene_df, patch_idx)
        if dom_root is None:
            return None
        merged_root = hcb_merge_map.get(original_root_hint or dom_root, original_root_hint or dom_root)
        if dom_root.startswith("Non-pathway "):
            base_subtoken, category = dom_root, "bank"
        else:
            child_name = leaf_to_child.get((dom_root, dom_pathway), dom_pathway)
            base_subtoken = child_name if merged_root == dom_root else f"{dom_root} / {child_name}"
            category = "reactome"
        return {
            "patch_idx": patch_idx, "root_name": merged_root, "original_root_name": dom_root,
            "pathway_name": dom_pathway, "base_subtoken_name": base_subtoken, "category": category,
        }

    if not patch_df.empty:
        records = [
            rec for _, row in patch_df.iterrows()
            if (rec := _record_for_patch(int(row["patch_idx"]), str(row["root_name"]))) is not None
        ]
    else:
        records = [
            rec for pidx in sorted(gene_df["patch_idx"].astype(int).unique().tolist())
            if (rec := _record_for_patch(int(pidx))) is not None
        ]

    patch_meta = pd.DataFrame(records)
    if patch_meta.empty:
        raise ValueError("Unable to derive patch metadata")

    subtoken_rows = []
    for (root_name, base_subtoken_name, category), group in patch_meta.groupby(
        ["root_name", "base_subtoken_name", "category"], sort=True
    ):
        patch_indices = group["patch_idx"].astype(int).tolist()
        max_patches = max(len(patch_indices), 1) if category == "background" else 16
        subtoken_rows.extend(split_subtoken_patch_bins(root_name, base_subtoken_name, patch_indices, max_patches))

    subtoken_rows.sort(key=lambda r: (r["root_name"], r["patch_indices"][0] if r["patch_indices"] else 0, r["subtoken_name"]))
    subtoken_lookup = {pidx: r["subtoken_name"] for r in subtoken_rows for pidx in r["patch_indices"]}
    patch_meta["subtoken_name"] = patch_meta["patch_idx"].map(subtoken_lookup)
    if patch_meta["subtoken_name"].isna().any():
        raise ValueError("Missing subtoken assignments for patches")
    return patch_meta, subtoken_rows


def build_masks(
    mapping_path,
    reactome_pathways_path,
    reactome_relations_path,
    hcb_merge_spec_path,
    output_dir=None,
):
    """Build Phase 2 [194, 1024] & Phase 3 [1024, 194] masks and optionally save to disk."""
    with open(hcb_merge_spec_path) as f:
        hcb_merge = json.load(f)
    _, subtoken_rows = build_patch_metadata(mapping_path, hcb_merge, reactome_pathways_path, reactome_relations_path)

    subtoken_map = {}
    for row in subtoken_rows:
        new_root = ROOT_REMAP.get(row["root_name"], row["root_name"])
        if new_root is None:
            continue
        name = f"{new_root} :: {row['subtoken_name'].split(' :: ', 1)[1]}"
        if name not in subtoken_map:
            subtoken_map[name] = {"root_name": new_root, "subtoken_name": name, "patch_indices": set()}
        subtoken_map[name]["patch_indices"].update(row["patch_indices"])

    final_rows = sorted(
        subtoken_map.values(),
        key=lambda r: (r["root_name"], sorted(r["patch_indices"])[0] if r["patch_indices"] else 0, r["subtoken_name"]),
    )
    subtoken_names = [r["subtoken_name"] for r in final_rows]
    root_names = sorted({r["root_name"] for r in final_rows})
    n_roots, n_subtokens = len(root_names), len(subtoken_names)
    n_tokens = 1 + n_roots + n_subtokens

    sub_idx = {n: i for i, n in enumerate(subtoken_names)}
    root_idx = {n: i for i, n in enumerate(root_names)}
    subtoken_to_patch_mask = torch.zeros(n_subtokens, N_PATCHES, dtype=torch.bool)
    root_to_patch_mask = torch.zeros(n_roots, N_PATCHES, dtype=torch.bool)
    for row in final_rows:
        si, ri = sub_idx[row["subtoken_name"]], root_idx[row["root_name"]]
        for p in row["patch_indices"]:
            subtoken_to_patch_mask[si, p] = True
            root_to_patch_mask[ri, p] = True

    phase2_mask = torch.zeros(n_tokens, N_PATCHES, dtype=torch.bool)
    phase2_mask[0, :] = True
    phase2_mask[1: 1 + n_roots, :] = root_to_patch_mask
    phase2_mask[1 + n_roots:, :] = subtoken_to_patch_mask

    phase3_mask = torch.zeros(N_PATCHES, n_tokens, dtype=torch.bool)
    phase3_mask[:, 1 + n_roots:] = subtoken_to_patch_mask.T

    token_names = ["[CLS]"] + root_names + subtoken_names
    result = {
        "phase2_mask": phase2_mask,
        "phase3_mask": phase3_mask,
        "subtoken_to_patch_mask": subtoken_to_patch_mask,
        "root_to_patch_mask": root_to_patch_mask,
        "token_names": token_names,
        "root_names": root_names,
        "subtoken_names": subtoken_names,
        "n_tokens": n_tokens,
        "n_roots": n_roots,
        "n_subtokens": n_subtokens,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(phase2_mask, out / "phase2_mask.pt")
        torch.save(phase3_mask, out / "phase3_mask.pt")
        torch.save(subtoken_to_patch_mask, out / "subtoken_to_patch_mask.pt")
        torch.save(root_to_patch_mask, out / "root_to_patch_mask.pt")
        with open(out / "token_names.pkl", "wb") as f:
            pickle.dump(token_names, f)
        print(f"Saved masks ({n_roots} roots, {n_subtokens} subtokens) to {out}")
    return result


# --------------------------------------------------------------------------- #
# Step 3: Patch-major 14x11 index tables & full canvas builder
# --------------------------------------------------------------------------- #

def build_gene_indices(mapping_path):
    """Build offline patch-major 14x11 pixel<->gene index tensors from the mapping CSV."""
    df = pd.read_csv(mapping_path)
    gene_rows = df[df["row_kind"] == "gene"].copy()
    gene_names = gene_rows["gene"].unique().tolist()
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    n_genes = len(gene_names)

    pixel_to_gene = np.full(N_PIXELS, -1, dtype=np.int64)
    gene_pixels = [[] for _ in range(n_genes)]
    for _, row in gene_rows.iterrows():
        x, y = int(row["x"]), int(row["y"])
        gene_idx = gene_to_idx[row["gene"]]
        patch_idx = (y // PATCH_H) * GRID_W + (x // PATCH_W)
        within_idx = (y % PATCH_H) * PATCH_W + (x % PATCH_W)
        pixel_idx = patch_idx * PATCH_DIM + within_idx
        pixel_to_gene[pixel_idx] = gene_idx
        gene_pixels[gene_idx].append(pixel_idx)

    max_copies = max(len(p) for p in gene_pixels) if gene_pixels else 0
    gene_to_pixels_arr = np.full((n_genes, max_copies), -1, dtype=np.int64)
    for i, pixels in enumerate(gene_pixels):
        gene_to_pixels_arr[i, : len(pixels)] = pixels

    gene_copy_count = np.array([len(p) for p in gene_pixels], dtype=np.float32)
    gene_types = [str(gene_rows[gene_rows["gene"] == g]["gene_type"].iloc[0]) for g in gene_names]
    return {
        "pixel_to_gene_map": torch.from_numpy(pixel_to_gene),
        "gene_to_pixels": torch.from_numpy(gene_to_pixels_arr),
        "gene_copy_count": torch.from_numpy(gene_copy_count),
        "gene_names": gene_names,
        "gene_types": gene_types,
        "n_genes": n_genes,
        "max_copies": max_copies,
        "index_layout": INDEX_LAYOUT,
    }


def build_pixel_to_gene_agg_matrix(pixel_to_gene_map, n_genes):
    """Build sparse [157696, N_genes] averaging matrix across copies."""
    pixels = torch.arange(N_PIXELS, dtype=torch.long)
    genes = pixel_to_gene_map
    valid = genes >= 0
    valid_pixels, valid_genes = pixels[valid], genes[valid]
    copy_counts = torch.bincount(valid_genes, minlength=n_genes).float()
    inv_copy_count = torch.zeros(n_genes, dtype=torch.float32)
    inv_copy_count[copy_counts > 0] = 1.0 / copy_counts[copy_counts > 0]
    values = inv_copy_count[valid_genes]
    indices = torch.stack([valid_pixels, valid_genes], dim=0)
    return torch.sparse_coo_tensor(indices, values, size=(N_PIXELS, n_genes), dtype=torch.float32).coalesce()


def save_indices(output_dir, mapping_path):
    """Compute and save patch-major index tables and metadata.pt."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    indices = build_gene_indices(mapping_path)
    agg_matrix = build_pixel_to_gene_agg_matrix(indices["pixel_to_gene_map"], indices["n_genes"])
    torch.save(indices["pixel_to_gene_map"], out / "pixel_to_gene_map.pt")
    torch.save(indices["gene_to_pixels"], out / "gene_to_pixels.pt")
    torch.save(indices["gene_copy_count"], out / "gene_copy_count.pt")
    torch.save(agg_matrix, out / "pixel_to_gene_agg_matrix.pt")
    metadata = {
        "gene_names": indices["gene_names"],
        "gene_types": indices["gene_types"],
        "n_genes": indices["n_genes"],
        "max_copies": indices["max_copies"],
        "index_layout": INDEX_LAYOUT,
    }
    torch.save(metadata, out / "metadata.pt")
    print(f"Saved indices ({indices['n_genes']} genes, layout={INDEX_LAYOUT}) to {out}")
    return indices, agg_matrix


def build_canvas(sources: str | Path, out: str | Path, h5ad: str | None = None) -> None:
    """Run all three canvas build stages in-process: layout CSV -> masks -> indices."""
    sources_dir, out_dir = Path(sources), Path(out)
    missing = [f for f in REQUIRED_CANVAS_SOURCES if not (sources_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing required canvas sources in {sources_dir}: {missing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = out_dir / "mapping_rect_352x448.csv"
    run_canvas_map(
        gtf_path=sources_dir / "gencode_v47.gtf.gz",
        pathways_path=sources_dir / "ReactomePathways.txt",
        relations_path=sources_dir / "ReactomePathwaysRelation.txt",
        gmt_path=sources_dir / "ReactomePathways.gmt",
        mapping_out=mapping,
        h5ad_path=h5ad,
        viz_out=out_dir / "canvas_preview.png" if h5ad else None,
    )
    build_masks(
        mapping_path=mapping,
        reactome_pathways_path=sources_dir / "ReactomePathways.txt",
        reactome_relations_path=sources_dir / "ReactomePathwaysRelation.txt",
        hcb_merge_spec_path=sources_dir / "hcb_merge_v1_23reactome.json",
        output_dir=out_dir / "masks",
    )
    save_indices(out_dir / "indices", mapping)
    print(f"Canvas build complete under {out_dir}")


# --------------------------------------------------------------------------- #
# Raw h5ad preprocessing (CSR mmap + Welch-t BH-FDR DEG stats)
# --------------------------------------------------------------------------- #

def _looks_like_gene_guide(label):
    text = str(label).strip()
    return bool(
        re.match(r"^sg[A-Z0-9]", text)
        or re.search(r"(?:_p[A-Za-z]+\d+|-p[A-Za-z]+\d+|_g\d+|-g\d+)$", text)
    )


def normalize_condition_label(condition, mode="gene"):
    """Normalize raw condition labels before grouping cells for DEG stats."""
    raw = str(condition).strip()
    collapsed = re.sub(r"\s+", " ", raw)
    has_double_guide = "__" in collapsed
    if has_double_guide:
        collapsed = collapsed.split("__", 1)[0]
    if collapsed.lower() in PREP_CONTROL_TOKENS:
        return "control"
    mode = str(mode or "gene").lower()
    if mode in ("none", "raw", "drug") or (mode == "auto" and not _looks_like_gene_guide(collapsed)):
        return collapsed

    split_pattern = r"\s*(?:\+|;|,|&|_|\band\b)\s*" if has_double_guide else r"\s*(?:\+|;|,|&|\band\b)\s*"
    genes = []
    for part in re.split(split_pattern, collapsed, flags=re.IGNORECASE):
        gene = _canonicalize_gene(part)
        gene_lower = gene.lower()
        if re.fullmatch(r"negctrl\d*", gene_lower):
            continue
        if gene and gene_lower not in PREP_CONTROL_TOKENS:
            genes.append(gene.upper())
    return "+".join(sorted(dict.fromkeys(genes))) if genes else "control"


def _resolve_col(df, requested_col, kind, default_val):
    if requested_col in (None, "", "none", default_val):
        return default_val if requested_col in (None, "", default_val) else requested_col
    for col in [c.strip() for c in str(requested_col).split(",") if c.strip()]:
        if col == "index" and kind == "var":
            return "index"
        if col in df.columns:
            return col
    raise KeyError(f"None of requested {kind} columns exist: {requested_col}")


def _filter_to_v22_genes(adata, v22_genes, gene_name_col="index"):
    ds_genes = pd.Series(adata.var.index.astype(str)) if gene_name_col == "index" else adata.var[gene_name_col].astype(str)
    mask = ds_genes.isin(v22_genes).values
    return adata[:, mask].copy() if int(mask.sum()) > 0 else adata


def _select_expression_matrix(adata, matrix_layer=None):
    layer = str(matrix_layer or "X").strip()
    if layer in ("", "X", "x", "none"):
        return adata.X, "X"
    if layer.startswith("layers/"):
        layer = layer.split("/", 1)[1]
    if layer not in adata.layers:
        raise KeyError(f"Requested matrix layer '{matrix_layer}' not found")
    return adata.layers[layer], f"layers/{layer}"


def _filter_obs_rows(adata, required_obs_cols=None, drop_missing_obs=False):
    cols = [c.strip() for c in str(required_obs_cols or "").split(",") if c.strip()]
    if not cols:
        return adata
    missing = [c for c in cols if c not in adata.obs.columns]
    if missing:
        raise KeyError(f"Required obs columns not found: {missing}")
    if not drop_missing_obs:
        return adata
    keep = np.ones(adata.n_obs, dtype=bool)
    for col in cols:
        values = adata.obs[col]
        keep &= (~values.isna()).to_numpy() & (~values.astype(str).str.strip().str.lower().isin(["", "nan", "none"])).to_numpy()
    return adata[keep].copy()


def h5ad_to_mmap(
    h5ad_path,
    output_dir,
    v22_genes=None,
    gene_name_col="index",
    matrix_layer=None,
    required_obs_cols=None,
    drop_missing_obs=False,
):
    """Convert an h5ad file to sparse CSR numpy arrays + parquet metadata."""
    import scanpy as sc

    os.makedirs(output_dir, exist_ok=True)
    adata = sc.read_h5ad(h5ad_path)
    adata = _filter_obs_rows(adata, required_obs_cols=required_obs_cols, drop_missing_obs=drop_missing_obs)
    gene_name_col = _resolve_col(adata.var, gene_name_col, "var", "index")
    if v22_genes is not None:
        adata = _filter_to_v22_genes(adata, v22_genes, gene_name_col)

    selected_matrix, selected_name = _select_expression_matrix(adata, matrix_layer)
    X = selected_matrix.tocsr() if sparse.issparse(selected_matrix) else sparse.csr_matrix(selected_matrix)
    if X.data.dtype != np.float32:
        X.data = X.data.astype(np.float32)
    adata.X = X

    np.save(os.path.join(output_dir, "data.npy"), X.data)
    np.save(os.path.join(output_dir, "indices.npy"), X.indices)
    np.save(os.path.join(output_dir, "indptr.npy"), X.indptr)
    adata.obs.to_parquet(os.path.join(output_dir, "obs.parquet"))
    adata.var.to_parquet(os.path.join(output_dir, "var.parquet"))
    pd.DataFrame([{
        "n_obs": int(adata.n_obs), "n_vars": int(adata.n_vars),
        "nnz": int(X.nnz), "density": float(X.nnz / (adata.n_obs * adata.n_vars)),
        "matrix_layer": selected_name,
    }]).to_parquet(os.path.join(output_dir, "shape.parquet"))
    return adata


class MmapAnnDataView:
    """Minimal AnnData-like view backed by saved sparse CSR mmap arrays."""

    def __init__(self, mmap_dir):
        mmap_dir = os.fspath(mmap_dir)
        self.obs = pd.read_parquet(os.path.join(mmap_dir, "obs.parquet"))
        self.var = pd.read_parquet(os.path.join(mmap_dir, "var.parquet"))
        data = np.load(os.path.join(mmap_dir, "data.npy"), mmap_mode="r")
        indices = np.load(os.path.join(mmap_dir, "indices.npy"), mmap_mode="r")
        indptr = np.load(os.path.join(mmap_dir, "indptr.npy"), mmap_mode="r")
        self.X = sparse.csr_matrix((data, indices, indptr), shape=(len(self.obs), len(self.var)))
        self.n_obs, self.n_vars = self.X.shape


def build_control_mask(raw_conditions, control_value=None, control_pattern=None):
    src = pd.Series(raw_conditions).astype(str).str.strip()
    generic = src.str.lower().isin(PREP_CONTROL_TOKENS)
    if control_pattern is not None:
        prefixes = [p.strip().lower() for p in control_pattern.split(",")]
        return generic | src.str.lower().apply(lambda s: any(s.startswith(p) for p in prefixes))
    ctrl_vals = [v.strip().lower() for v in str(control_value).split(",")]
    return generic | src.str.lower().isin(ctrl_vals)


def save_normalized_conditions(
    adata, output_dir, condition_col, normalize_condition, normalized_condition_col,
    control_value=None, control_pattern=None,
):
    if str(normalize_condition).lower() in ("none", "raw", "false", "0"):
        return
    obs = adata.obs.copy()
    raw_conditions = obs[condition_col].astype(str).values
    obs[normalized_condition_col] = [normalize_condition_label(x, normalize_condition) for x in raw_conditions]
    ctrl_mask = build_control_mask(raw_conditions, control_value, control_pattern).to_numpy()
    ctrl_mask |= obs[normalized_condition_col].astype(str).str.lower().isin(PREP_CONTROL_TOKENS).to_numpy()
    obs.loc[ctrl_mask, normalized_condition_col] = "control"
    obs.to_parquet(os.path.join(output_dir, "obs.parquet"))
    obs[[condition_col, normalized_condition_col]].astype(str).groupby(
        [condition_col, normalized_condition_col]
    ).size().reset_index(name="n_cells").to_parquet(os.path.join(output_dir, "condition_normalization.parquet"))


def _benjamini_hochberg(pvals):
    pvals = np.asarray(pvals)
    n = len(pvals)
    if n == 0:
        return pvals
    sorted_idx = np.argsort(pvals)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    fdr = np.clip(np.minimum.accumulate((pvals[sorted_idx] * n / ranks)[::-1])[::-1], 0, 1)
    result = np.empty_like(fdr)
    result[sorted_idx] = fdr
    return result


def compute_deg_stats(
    adata, condition_col, control_value=None, control_pattern=None, group_col=None,
    min_cells=5, normalize_condition="none", normalized_condition_col="perturbation_normalized",
):
    """Compute Welch t-test and BH-FDR stats per condition vs control."""
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(it, **_kwargs):
            return it

    df = adata.obs.copy()
    raw_conditions = df[condition_col].astype(str).values
    if str(normalize_condition).lower() not in ("none", "raw", "false", "0"):
        conditions = np.array([normalize_condition_label(x, normalize_condition) for x in raw_conditions], dtype=object)
    else:
        conditions = raw_conditions
    groups = df[group_col].astype(str).values if group_col and group_col in df.columns else ["default"] * len(df)

    ctrl_mask = build_control_mask(raw_conditions, control_value, control_pattern)
    if str(normalize_condition).lower() not in ("none", "raw", "false", "0"):
        ctrl_mask |= pd.Series(conditions).astype(str).str.lower().isin(PREP_CONTROL_TOKENS)
    if ctrl_mask.sum() == 0:
        return {}

    X = adata.X.tocsr() if sparse.issparse(adata.X) else sparse.csr_matrix(np.asarray(adata.X))
    n_genes = adata.n_vars

    def _log1p_mean_var(row_idx):
        n = int(len(row_idx))
        if n == 0:
            z = np.zeros(n_genes, dtype=np.float32)
            return z, z, 0
        sub = X[row_idx].astype(np.float32, copy=True)
        sub.data = np.log1p(sub.data)
        mean = np.asarray(sub.mean(axis=0)).ravel().astype(np.float32)
        if n <= 1:
            return mean, np.zeros_like(mean), n
        second = np.asarray(sub.power(2).mean(axis=0)).ravel().astype(np.float32)
        var = np.maximum((second - mean * mean) * (n / (n - 1)), 0).astype(np.float32)
        return mean, var, n

    group_ctrl_idx, group_pert_idx = defaultdict(list), defaultdict(list)
    for idx, (cond, grp) in enumerate(zip(conditions, groups)):
        if ctrl_mask[idx]:
            group_ctrl_idx[grp].append(idx)
        else:
            group_pert_idx[(grp, cond)].append(idx)

    group_ctrl_stats = {
        grp: _log1p_mean_var(np.array(idxs, dtype=np.int64))
        for grp, idxs in group_ctrl_idx.items() if len(idxs) >= min_cells
    }
    deg_stats = {}
    for (grp, cond), pert_list in tqdm(group_pert_idx.items(), desc="DEG"):
        ctrl_stats = group_ctrl_stats.get(grp)
        if ctrl_stats is None or len(pert_list) < min_cells:
            continue
        ctrl_mean, ctrl_var, n_ctrl = ctrl_stats
        pert_mean, pert_var, n_pert = _log1p_mean_var(np.array(pert_list, dtype=np.int64))
        shift = pert_mean - ctrl_mean
        log2fc = np.log2((np.expm1(pert_mean) + 1e-9) / (np.expm1(ctrl_mean) + 1e-9))
        denom = pert_var / max(n_pert, 1) + ctrl_var / max(n_ctrl, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t_stat = np.divide(shift, np.sqrt(denom), out=np.zeros_like(shift, dtype=np.float32), where=denom > 0)
            df_den = (pert_var ** 2) / (max(n_pert, 1) ** 2 * max(n_pert - 1, 1)) + (ctrl_var ** 2) / (max(n_ctrl, 1) ** 2 * max(n_ctrl - 1, 1))
            dof = np.divide(denom ** 2, df_den, out=np.ones_like(shift, dtype=np.float32), where=df_den > 0)
            pvals = 2.0 * scipy_stats.t.sf(np.abs(t_stat), dof)
            pvals[(denom <= 0) & (np.abs(shift) > 0)] = 0.0
        padj = _benjamini_hochberg(np.nan_to_num(pvals, nan=1.0))
        deg_stats[f"{grp}||{cond}"] = {
            "lfc": log2fc.astype(np.float32),
            "log_mean_shift": shift.astype(np.float32),
            "log2fc": log2fc.astype(np.float32),
            "padj": padj.astype(np.float32),
            "n_ctrl": np.int32(n_ctrl),
            "n_pert": np.int32(n_pert),
        }
    return deg_stats


def save_deg_stats(deg_stats, output_path):
    with open(output_path, "wb") as f:
        pickle.dump(deg_stats, f)


def preprocess_perturbation(args) -> None:
    """Convert raw h5ad to sparse CSR mmap and compute per-condition DEG stats."""
    import scanpy as sc

    if args.h5ad is None and args.mmap_dir is None:
        raise ValueError("Either --h5ad or --mmap-dir is required.")
    os.makedirs(args.output_dir, exist_ok=True)
    v22_genes = None
    if not args.no_filter_genes:
        meta = torch.load(os.path.join(args.v22_indices_dir, "metadata.pt"), weights_only=True)
        v22_genes = set(str(g) for g in meta["gene_names"])

    if args.mmap_dir is not None and args.skip_mmap:
        adata = MmapAnnDataView(args.mmap_dir)
    elif not args.skip_mmap:
        adata = h5ad_to_mmap(
            args.h5ad, args.output_dir, v22_genes=v22_genes, gene_name_col=args.gene_name_col,
            matrix_layer=args.matrix_layer, required_obs_cols=args.required_obs_cols,
            drop_missing_obs=args.drop_missing_obs,
        )
    else:
        adata = _filter_obs_rows(sc.read_h5ad(args.h5ad), args.required_obs_cols, args.drop_missing_obs)
        gcol = _resolve_col(adata.var, args.gene_name_col, "var", "index")
        if v22_genes is not None:
            adata = _filter_to_v22_genes(adata, v22_genes, gcol)
        mat, _ = _select_expression_matrix(adata, args.matrix_layer)
        adata.X = mat.tocsr() if sparse.issparse(mat) else sparse.csr_matrix(mat)

    if not args.skip_deg:
        cond_col = _resolve_col(adata.obs, args.condition_col, "obs", args.condition_col)
        ctrl_col = _resolve_col(adata.obs, args.control_col or cond_col, "obs", cond_col)
        grp_col = _resolve_col(adata.obs, args.group_col, "obs", None)
        save_normalized_conditions(
            adata, args.output_dir, ctrl_col, args.normalize_condition, args.normalized_condition_col,
            control_value=args.control_value, control_pattern=args.control_pattern,
        )
        deg = compute_deg_stats(
            adata, condition_col=ctrl_col, control_value=args.control_value,
            control_pattern=args.control_pattern, group_col=grp_col, min_cells=args.min_cells,
            normalize_condition=args.normalize_condition, normalized_condition_col=args.normalized_condition_col,
        )
        save_deg_stats(deg, os.path.join(args.output_dir, f"{args.dataset_name}_deg_stats.pkl"))


# --------------------------------------------------------------------------- #
# Online CSR mmap reader & PerturbV3ConditionDataset
# --------------------------------------------------------------------------- #

class SparseMmapStore:
    """Read-only memory-mapped sparse CSR store."""

    def __init__(self, mmap_dir, n_vars=None, load_obs=True):
        mmap_dir = os.fspath(mmap_dir)
        self.data = np.load(os.path.join(mmap_dir, "data.npy"), mmap_mode="r")
        self.indices = np.load(os.path.join(mmap_dir, "indices.npy"), mmap_mode="r")
        self.indptr = np.load(os.path.join(mmap_dir, "indptr.npy"), mmap_mode="r")
        self.n_obs = len(self.indptr) - 1
        self.n_vars = self._resolve_n_vars(mmap_dir, n_vars)
        obs_path = os.path.join(mmap_dir, "obs.parquet")
        self.obs = pd.read_parquet(obs_path) if load_obs and os.path.exists(obs_path) else None

    def _resolve_n_vars(self, mmap_dir, n_vars):
        if n_vars is not None:
            return int(n_vars)
        shape_path = os.path.join(mmap_dir, "shape.parquet")
        if os.path.exists(shape_path):
            shape_df = pd.read_parquet(shape_path)
            for col in ("n_vars", "n_genes"):
                if col in shape_df.columns:
                    return int(shape_df[col].iloc[0])
        return int(np.max(self.indices)) + 1 if len(self.indices) > 0 else 0

    def close(self):
        for array in (self.data, self.indices, self.indptr):
            mmap_obj = getattr(array, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def getrow(self, i):
        start, end = self.indptr[i], self.indptr[i + 1]
        return self.indices[start:end], self.data[start:end]

    def getrow_dense(self, i, n_cols=None):
        n_cols = self.n_vars if n_cols is None else n_cols
        indices, data = self.getrow(i)
        row = np.zeros(n_cols, dtype=np.float32)
        row[indices] = data
        return row


def infer_dataset_name(data_path: str | os.PathLike[str], dataset_name: Optional[str] = None) -> Optional[str]:
    if dataset_name and str(dataset_name).lower() != "auto":
        return str(dataset_name).lower()
    path = str(data_path).lower()
    for name in V3_DATASET_PRESETS:
        if name in path:
            return name
    return None


def _resolve_arg(value: Any, preset: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    return (preset.get(key, default) if preset else default) if value in (None, "", "auto") else value


def parse_gene_condition(condition_name: Any) -> List[str]:
    raw = str(condition_name).strip()
    if raw.lower() in CONTROL_TOKENS:
        return []
    if "__" in raw:
        raw = raw.split("__", 1)[0]
    genes = []
    for part in re.split(r"\s*(?:\+|;|,|&|\band\b)\s*", raw, flags=re.IGNORECASE):
        gene = _canonicalize_gene(part)
        if gene and gene.lower() not in CONTROL_TOKENS:
            genes.append(gene.upper())
    return sorted(dict.fromkeys(genes))


def _load_deg_stats(path: Optional[str | os.PathLike[str]]) -> Optional[Mapping[str, Any]]:
    if path is None or str(path).strip() in ("", "none", "None"):
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"DEG stats file not found: {path}")
    if path.suffix.lower() in {".pkl", ".pickle"}:
        with path.open("rb") as fh:
            return pickle.load(fh)
    if path.suffix.lower() == ".npz":
        return dict(np.load(path, allow_pickle=True))
    raise ValueError(f"Unsupported DEG stats suffix: {path.suffix}")


def _condition_id(condition_name: str, buckets: int = 50000) -> int:
    digest = hashlib.blake2b(str(condition_name).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % int(buckets)


def _stable_cache_key(parts: Mapping[str, Any]) -> str:
    return hashlib.blake2b(json.dumps(parts, sort_keys=True, default=str).encode("utf-8"), digest_size=8).hexdigest()


def load_genept_lookup(path: str | os.PathLike[str], genept_dim: int = 1536) -> Dict[str, np.ndarray]:
    """Load GenePT embeddings {UPPER(symbol): unit-norm float32 vec} with symbol aliases."""
    with open(path, "rb") as fh:
        raw = pickle.load(fh)
    out: Dict[str, np.ndarray] = {}
    for sym, vec in raw.items():
        v = np.asarray(vec, dtype=np.float32).flatten()
        if v.shape[0] != genept_dim:
            continue
        n = float(np.linalg.norm(v))
        out[str(sym).upper()] = v / n if n > 0 else v
    for data_sym, emb_sym in _GENEPT_INV_RENAME.items():
        k = emb_sym.upper()
        if k in out and data_sym.upper() not in out:
            out[data_sym.upper()] = out[k]
    return out


class PerturbV3ConditionDataset(Dataset):
    """Condition-level perturbation dataset returning control/delta targets and canvas slots."""

    def __init__(
        self,
        *,
        data_path: str | os.PathLike[str],
        indices_dir: str | os.PathLike[str],
        dataset_name: Optional[str] = None,
        deg_stats_path: Optional[str | os.PathLike[str]] = None,
        condition_col: Optional[str] = None,
        group_col: Optional[str] = None,
        control_col: Optional[str] = None,
        control_value: Optional[str] = None,
        gene_name_col: Optional[str] = None,
        condition_mode: str = "auto",
        perturb_type: str = "auto",
        split: str = "train",
        split_strategy: str = "condition",
        val_split: float = 0.1,
        test_split: float = 0.1,
        gears_test_gene_frac: float = 0.2,
        gears_val_gene_frac: float = 0.1,
        normalize: str = "cpm_log1p",
        top_deg: int = 300,
        top_deg_source: str = "target_delta",
        deg_fdr_thresh: float = 0.05,
        deg_lfc_thresh: float = 0.5,
        max_conditions: Optional[int] = None,
        max_cells_per_mean: Optional[int] = None,
        benchmark_cells_per_condition: int = 0,
        cache_dir: Optional[str | os.PathLike[str]] = None,
        force_rebuild_cache: bool = False,
        seed: int = 42,
        verbose: bool = True,
        genept_lookup: Optional[Mapping[str, Any]] = None,
        genept_dim: int = 1536,
    ) -> None:
        self.data_path = Path(data_path)
        self.indices_dir = Path(indices_dir)
        self.dataset_name = infer_dataset_name(self.data_path, dataset_name) or "unknown"
        self.preset = V3_DATASET_PRESETS.get(self.dataset_name, {})
        self.condition_col = str(_resolve_arg(condition_col, self.preset, "condition_col", "perturbation_normalized"))
        self.group_col = _resolve_arg(group_col, self.preset, "group_col", "none")
        self.control_col = str(_resolve_arg(control_col, self.preset, "control_col", self.condition_col))
        self.control_value = str(_resolve_arg(control_value, self.preset, "control_value", "control"))
        self.gene_name_col = str(_resolve_arg(gene_name_col, self.preset, "gene_name_col", "index"))
        self.condition_mode = str(_resolve_arg(condition_mode, self.preset, "condition_mode", "gene")).lower()
        self.perturb_type = str(_resolve_arg(perturb_type, self.preset, "perturb_type", "KO"))
        self.split = str(split)
        self.split_strategy = str(split_strategy)
        self.val_split = float(val_split)
        self.test_split = float(test_split)
        self.gears_test_gene_frac = float(gears_test_gene_frac)
        self.gears_val_gene_frac = float(gears_val_gene_frac)
        self.normalize = str(normalize)
        self.top_deg = int(top_deg)
        self.top_deg_source = str(top_deg_source).lower()
        self.deg_fdr_thresh = float(deg_fdr_thresh)
        self.deg_lfc_thresh = float(deg_lfc_thresh)
        self.max_conditions = None if max_conditions is None else int(max_conditions)
        self.max_cells_per_mean = None if max_cells_per_mean is None else int(max_cells_per_mean)
        self.benchmark_cells_per_condition = int(benchmark_cells_per_condition)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.genept_lookup = genept_lookup
        self.genept_dim = int(genept_dim)
        self.current_epoch = 0
        if self.normalize not in {"none", "cpm_log1p"}:
            raise ValueError("normalize must be 'none' or 'cpm_log1p'")
        if self.top_deg_source not in {"target_delta", "deg_stats"}:
            raise ValueError("top_deg_source must be 'target_delta' or 'deg_stats'")

        self.obs_df = pd.read_parquet(self.data_path / "obs.parquet")
        self.var_df = pd.read_parquet(self.data_path / "var.parquet")
        self.store = SparseMmapStore(self.data_path, load_obs=False)
        self.n_vars = int(self.store.n_vars)
        self._load_indices()
        self._resolve_gene_names()
        self._build_gene_mapping()
        self.deg_stats = _load_deg_stats(deg_stats_path)

        records = self._apply_split(self._build_condition_records())
        self.records = records[: self.max_conditions] if self.max_conditions is not None else records
        if not self.records:
            raise ValueError(f"No condition records for split={self.split!r} in {self.data_path}")

        self.cache_dir = Path(cache_dir) if cache_dir else self.data_path / ".perturb_v3_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = _stable_cache_key({
            "dataset": self.dataset_name,
            "data": str(self.data_path.resolve()),
            "indices": str(self.indices_dir.resolve()),
            "split": self.split,
            "strategy": self.split_strategy,
            "val_split": self.val_split,
            "test_split": self.test_split,
            "top_deg": self.top_deg,
            "top_deg_source": self.top_deg_source,
            "deg_fdr": self.deg_fdr_thresh,
            "deg_lfc": self.deg_lfc_thresh,
            "normalize": self.normalize,
            "max_cells_per_mean": self.max_cells_per_mean,
            "records": [(r["group_key"], r["condition_name"]) for r in self.records],
            "deg_stats": None if deg_stats_path is None else str(Path(deg_stats_path).resolve()),
            "payload_feature_version": "patch_major_14x11_v3",
        })
        self.cache_path = self.cache_dir / f"perturb_v3_condition_cache_{self.dataset_name}_{self.split}_{cache_key}.pt"
        if self.cache_path.exists() and not force_rebuild_cache:
            payload = torch.load(self.cache_path, map_location="cpu", weights_only=False)
            self.records = list(payload["records"])
            self.payloads = list(payload["payloads"])
        else:
            self._precompute_condition_payloads()
            torch.save({"records": self.records, "payloads": self.payloads}, self.cache_path)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _load_indices(self) -> None:
        self.gene_copy_count = torch.load(self.indices_dir / "gene_copy_count.pt", map_location="cpu", weights_only=True).float()
        self.metadata = torch.load(self.indices_dir / "metadata.pt", map_location="cpu", weights_only=True)
        raw_g2p = torch.load(self.indices_dir / "gene_to_pixels.pt", map_location="cpu", weights_only=True).long()
        self.gene_to_pixels = ensure_patch_major_pixels(raw_g2p, self.metadata)
        self.gene_names = [str(g) for g in self.metadata["gene_names"]]
        self.n_genes = int(self.metadata["n_genes"])
        self.gene_name_to_v22_idx = {g: i for i, g in enumerate(self.gene_names)}
        self.gene_name_upper_to_v22_idx = {g.upper(): i for i, g in enumerate(self.gene_names)}
        valid = self.gene_to_pixels >= 0
        gene_grid = torch.arange(self.n_genes, dtype=torch.long).unsqueeze(1).expand_as(self.gene_to_pixels)
        self.canvas_pixel_indices = self.gene_to_pixels[valid].long()
        self.canvas_gene_indices = gene_grid[valid].long()

    def _resolve_gene_names(self) -> None:
        if self.gene_name_col in self.var_df.columns:
            fallback = self.var_df[self.gene_name_col].astype(str).tolist()
            primary = self.var_df.index.astype(str).tolist()
            self.adata_gene_names = [p if p in self.gene_name_to_v22_idx else f for p, f in zip(primary, fallback)]
        else:
            self.adata_gene_names = self.var_df.index.astype(str).tolist()
        self.adata_gene_to_idx = {str(g): i for i, g in enumerate(self.adata_gene_names)}
        self.adata_gene_upper_to_idx = {str(g).upper(): i for i, g in enumerate(self.adata_gene_names)}

    def _build_gene_mapping(self) -> None:
        v22_indices, adata_indices = [], []
        for v22_idx, gene in enumerate(self.gene_names):
            adata_idx = self.adata_gene_to_idx.get(gene) or self.adata_gene_upper_to_idx.get(gene.upper())
            if adata_idx is not None:
                v22_indices.append(v22_idx)
                adata_indices.append(adata_idx)
        self.mappable_v22_indices = torch.tensor(v22_indices, dtype=torch.long)
        self.mappable_adata_indices = torch.tensor(adata_indices, dtype=torch.long)
        self.mappable_adata_indices_np = self.mappable_adata_indices.numpy()
        self.n_mappable_genes = int(len(v22_indices))

    def _resolve_groups(self) -> np.ndarray:
        if self.group_col in (None, "", "none", "None") or str(self.group_col) not in self.obs_df.columns:
            return np.array(["default"] * len(self.obs_df), dtype=object)
        return self.obs_df[str(self.group_col)].astype(str).values

    def _is_control(self, value: Any) -> bool:
        text = str(value).strip().lower()
        accepted = {v.strip().lower() for v in self.control_value.split(",") if v.strip()}
        return text in accepted or text in CONTROL_TOKENS

    def _build_condition_records(self) -> List[Dict[str, Any]]:
        for col in (self.condition_col, self.control_col):
            if col not in self.obs_df.columns:
                raise KeyError(f"column {col!r} not found in obs columns")
        conditions = self.obs_df[self.condition_col].astype(str).values
        controls = self.obs_df[self.control_col].astype(str).values
        groups = self._resolve_groups()
        group_controls: Dict[str, List[int]] = defaultdict(list)
        condition_cells: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for idx, (cond, ctrl, group) in enumerate(zip(conditions, controls, groups)):
            gkey = str(group)
            if self._is_control(ctrl) or self._is_control(cond):
                group_controls[gkey].append(idx)
            else:
                condition_cells[(gkey, str(cond))].append(idx)
        records = []
        for (gkey, cname), pert_indices in sorted(condition_cells.items()):
            ctrl_arr = np.asarray(group_controls.get(gkey, []), dtype=np.int64)
            pert_arr = np.asarray(pert_indices, dtype=np.int64)
            if len(ctrl_arr) > 0 and len(pert_arr) > 0:
                records.append({"group_key": gkey, "condition_name": cname, "control_indices": ctrl_arr, "perturb_indices": pert_arr})
        return records

    def _apply_split(self, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.split_strategy in {"none", "all", "None", ""}:
            return [dict(r, subgroup="all") for r in records]
        if self.split_strategy in {"gears", "gears_simulation"}:
            return self._apply_gears_split(records)
        if self.split_strategy in {"cell_holdout", "seen", "nonood"}:
            return self._apply_cell_holdout_split(records)
        if self.split_strategy != "condition":
            raise ValueError("split_strategy must be condition, gears_simulation, cell_holdout, or none")
        rng = np.random.default_rng(self.seed)
        keys = sorted({f"{r['group_key']}||{r['condition_name']}" for r in records})
        rng.shuffle(keys)
        n_test, n_val = int(round(len(keys) * self.test_split)), int(round(len(keys) * self.val_split))
        test_keys, val_keys = set(keys[:n_test]), set(keys[n_test: n_test + n_val])
        selected = []
        for rec in records:
            key = f"{rec['group_key']}||{rec['condition_name']}"
            assigned = "test" if key in test_keys else "val" if key in val_keys else "train"
            if assigned == self.split:
                selected.append(dict(rec, subgroup=assigned))
        return selected

    def _apply_gears_split(self, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        names = sorted({str(r["condition_name"]) for r in records})
        single_genes = sorted({g[0] for n in names for g in [tuple(parse_gene_condition(n))] if len(g) == 1})
        rng = np.random.default_rng(self.seed)
        shuffled = np.array(single_genes, dtype=object)
        rng.shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * self.gears_test_gene_frac))) if len(shuffled) else 0
        n_val = max(1, int(round(len(shuffled) * self.gears_val_gene_frac))) if len(shuffled) else 0
        test_genes = {str(x) for x in shuffled[:n_test]}
        val_genes = {str(x) for x in shuffled[n_test: n_test + n_val]}

        split_lookup: Dict[str, Tuple[str, str]] = {}
        train_candidates = []
        for name in names:
            genes = set(parse_gene_condition(name))
            if not genes:
                continue
            if genes & test_genes:
                sub = "test/unseen_single" if len(genes) == 1 else ("test/combo_seen0" if len(genes - test_genes) == 0 else "test/combo_seen1")
                split_lookup[name] = ("test", sub)
            elif genes & val_genes:
                split_lookup[name] = ("val", "val/unseen_gene")
            else:
                train_candidates.append(name)

        combos = [n for n in train_candidates if len(parse_gene_condition(n)) > 1]
        rng.shuffle(combos)
        heldout = set(combos[: max(0, int(round(0.15 * len(combos))))])
        for name in train_candidates:
            split_lookup[name] = ("test", "test/combo_seen2") if name in heldout else ("train", "train")
        return [
            dict(rec, subgroup=split_lookup.get(str(rec["condition_name"]), ("train", "train"))[1])
            for rec in records
            if split_lookup.get(str(rec["condition_name"]), ("train", "train"))[0] == self.split
        ]

    def _cell_partition(self, indices: np.ndarray, salt: int) -> Dict[str, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64)
        rng = np.random.default_rng((int(self.seed) + int(salt)) % (2**32))
        perm = rng.permutation(len(idx))
        n_test, n_val = int(round(len(idx) * 0.2)), int(round(len(idx) * 0.1))
        return {
            "test": np.sort(idx[perm[:n_test]]),
            "val": np.sort(idx[perm[n_test:n_test + n_val]]),
            "train": np.sort(idx[perm[n_test + n_val:]]),
        }

    def _apply_cell_holdout_split(self, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        group_ctrl: Dict[str, Dict[str, np.ndarray]] = {}
        selected: List[Dict[str, Any]] = []
        for rec in records:
            group = str(rec["group_key"])
            if group not in group_ctrl:
                group_ctrl[group] = self._cell_partition(rec["control_indices"], salt=_condition_id(f"ctrl||{group}"))
            ctrl_idx = group_ctrl[group][self.split]
            pert_idx = self._cell_partition(rec["perturb_indices"], salt=_condition_id(f"{group}||{rec['condition_name']}"))[self.split]
            if len(ctrl_idx) > 0 and len(pert_idx) > 0:
                selected.append(dict(rec, control_indices=ctrl_idx, perturb_indices=pert_idx, subgroup="seen"))
        return selected

    def _raw_to_gene(self, row: np.ndarray) -> torch.Tensor:
        raw = torch.zeros(self.n_genes, dtype=torch.float32)
        if self.n_mappable_genes:
            raw[self.mappable_v22_indices] = torch.from_numpy(row[self.mappable_adata_indices_np]).float()
        if self.normalize == "cpm_log1p":
            total = float(raw.sum().item())
            return torch.log1p(raw / total * 1e6) if total > 0 else raw
        return raw

    def _get_cell_gene(self, cell_idx: int) -> torch.Tensor:
        return self._raw_to_gene(self.store.getrow_dense(int(cell_idx), n_cols=self.n_vars))

    def _mean_gene(self, indices: np.ndarray, batch_size: int = 512) -> torch.Tensor:
        if len(indices) == 0:
            return torch.zeros(self.n_genes, dtype=torch.float32)
        if self.max_cells_per_mean is not None and len(indices) > self.max_cells_per_mean:
            rng = np.random.default_rng(self.seed + len(indices))
            indices = np.sort(rng.choice(indices, size=int(self.max_cells_per_mean), replace=False)).astype(np.int64)
        total, count = torch.zeros(self.n_genes, dtype=torch.float64), 0
        for start in range(0, len(indices), batch_size):
            rows = [self._get_cell_gene(int(i)) for i in indices[start: start + batch_size]]
            if rows:
                total += torch.stack(rows).sum(dim=0).double()
                count += len(rows)
        return (total / count).float() if count else torch.zeros(self.n_genes, dtype=torch.float32)

    def _lookup_deg_stats(self, rec: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
        if self.deg_stats is None:
            return None
        group, cond = str(rec["group_key"]), str(rec["condition_name"])
        candidates = [f"{group}||{cond}", cond, f"default||{cond}"]
        if self.condition_mode == "gene":
            norm = "+".join(parse_gene_condition(cond))
            candidates.extend([f"{group}||{norm}", norm, f"default||{norm}"])
        for key in candidates:
            if key in self.deg_stats:
                return self.deg_stats[key]
        return None

    def _stats_array_to_gene(self, array: Any, fill: float = 0.0) -> torch.Tensor:
        out = torch.full((self.n_genes,), float(fill), dtype=torch.float32)
        if array is None or self.n_mappable_genes == 0:
            return out
        arr = np.asarray(array, dtype=np.float32).reshape(-1)
        limit = min(arr.size, self.n_vars)
        if limit <= 0:
            return out
        valid = self.mappable_adata_indices_np < limit
        if valid.any():
            out[self.mappable_v22_indices[torch.from_numpy(valid)]] = torch.from_numpy(
                arr[self.mappable_adata_indices_np[valid]]
            ).float()
        return out

    def _deg_masks(self, rec: Mapping[str, Any], target_delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        stats = self._lookup_deg_stats(rec)
        deg_mask = torch.zeros(self.n_genes, dtype=torch.bool)
        target_scores = target_delta.abs().clone()
        stat_scores = target_scores.clone()
        if stats is not None:
            padj = self._stats_array_to_gene(stats.get("padj", stats.get("pvals_adj")), fill=1.0)
            log2fc = self._stats_array_to_gene(stats.get("log2fc", stats.get("lfc", stats.get("log_mean_shift"))), fill=0.0)
            finite = torch.isfinite(padj) & torch.isfinite(log2fc)
            deg_mask = finite & (padj < self.deg_fdr_thresh) & (log2fc.abs() > self.deg_lfc_thresh)
            stat_scores = torch.where(torch.isfinite(log2fc), log2fc.abs(), stat_scores)

        if self.top_deg_source == "deg_stats" and deg_mask.any():
            candidate, scores = deg_mask, stat_scores
        else:
            scores = target_scores
            candidate = torch.isfinite(scores) & (scores > 0)
        top_mask = torch.zeros(self.n_genes, dtype=torch.bool)
        idx = torch.where(candidate)[0]
        if idx.numel() > 0 and self.top_deg > 0:
            selected = idx[torch.topk(scores[idx], k=min(self.top_deg, int(idx.numel())), largest=True).indices]
            top_mask[selected] = True
        return deg_mask, top_mask

    def _gene_slot_indices(self, condition_name: str) -> List[List[int]]:
        result: List[List[int]] = []
        for gene in parse_gene_condition(condition_name):
            idx = self.gene_name_upper_to_v22_idx.get(gene.upper())
            if idx is None:
                result.append([])
                continue
            pixels = self.gene_to_pixels[idx]
            result.append([int(p) for p in pixels[pixels >= 0].long().tolist()])
        return result

    def _genept_cond(self, condition_name: str) -> torch.Tensor:
        if self.genept_lookup is None:
            return torch.zeros(self.genept_dim, dtype=torch.float32)
        vecs = []
        for gene in parse_gene_condition(condition_name):
            g = gene.upper()
            v = self.genept_lookup.get(g) or self.genept_lookup.get(g + "1")
            if v is not None:
                vecs.append(torch.from_numpy(np.asarray(v, dtype=np.float32)))
        return torch.stack(vecs, 0).mean(0) if vecs else torch.zeros(self.genept_dim, dtype=torch.float32)

    def _precompute_condition_payloads(self) -> None:
        payloads, group_ctrl_cache = [], {}
        for idx, rec in enumerate(self.records, start=1):
            group = str(rec["group_key"])
            if group not in group_ctrl_cache:
                group_ctrl_cache[group] = self._mean_gene(rec["control_indices"])
            control_mean = group_ctrl_cache[group]
            perturb_mean = self._mean_gene(rec["perturb_indices"])
            target_delta = perturb_mean - control_mean
            deg_mask, top_deg_mask = self._deg_masks(rec, target_delta)
            payloads.append({
                "control_mean_gene": control_mean,
                "perturb_mean_gene": perturb_mean,
                "target_delta_gene": target_delta,
                "deg_mask_gene": deg_mask,
                "top_deg_mask_gene": top_deg_mask,
                "gene_slot_indices": self._gene_slot_indices(rec["condition_name"]),
            })
            if self.verbose and (idx == 1 or idx == len(self.records) or idx % 50 == 0):
                self._log(f"[{self.split}] v3 condition payloads {idx}/{len(self.records)}")
        self.payloads = payloads

    def __len__(self) -> int:
        return len(self.records)

    def _sample_cells(self, indices: np.ndarray, n: int, salt: int) -> torch.Tensor:
        if n <= 0:
            return torch.empty(0, self.n_genes, dtype=torch.float32)
        rng = np.random.default_rng(self.seed + 1000003 * self.current_epoch + int(salt))
        chosen = rng.choice(indices, size=n, replace=len(indices) < n).astype(np.int64)
        return torch.stack([self._get_cell_gene(int(i)) for i in chosen])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec, payload = self.records[int(idx)], self.payloads[int(idx)]
        item: Dict[str, Any] = {
            "condition_name": str(rec["condition_name"]),
            "group_key": str(rec["group_key"]),
            "subgroup": str(rec.get("subgroup", self.split)),
            "n_control_cells": int(len(rec["control_indices"])),
            "n_perturb_cells": int(len(rec["perturb_indices"])),
            "gene_slot_indices": payload["gene_slot_indices"],
            "control_mean_gene": payload["control_mean_gene"],
            "perturb_mean_gene": payload["perturb_mean_gene"],
            "target_delta_gene": payload["target_delta_gene"],
            "deg_mask_gene": payload["deg_mask_gene"],
            "top_deg_mask_gene": payload["top_deg_mask_gene"],
        }
        if self.genept_lookup is not None:
            item["genept_cond"] = self._genept_cond(str(rec["condition_name"]))
        if self.benchmark_cells_per_condition > 0:
            item["control_gene_cells"] = self._sample_cells(rec["control_indices"], self.benchmark_cells_per_condition, salt=17 * (idx + 1))
            item["perturbed_gene_cells"] = self._sample_cells(rec["perturb_indices"], self.benchmark_cells_per_condition, salt=31 * (idx + 1))
        return item


def _pad_gene_slot_indices(
    gene_slot_indices: Sequence[Sequence[Sequence[int]]], *, fixed_max_genes: int = 0, fixed_max_slots: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(gene_slot_indices)
    max_genes = max(int(fixed_max_genes) if fixed_max_genes > 0 else max((len(r) for r in gene_slot_indices), default=0), 1)
    max_slots = max(int(fixed_max_slots) if fixed_max_slots > 0 else max((len(s) for r in gene_slot_indices for s in r), default=0), 1)
    slot_tensor = torch.full((bsz, max_genes, max_slots), -1, dtype=torch.long)
    gene_mask = torch.zeros((bsz, max_genes), dtype=torch.bool)
    for row_idx, genes in enumerate(gene_slot_indices):
        for gene_idx, slots in enumerate(genes):
            if gene_idx >= max_genes or len(slots) == 0:
                continue
            vals = torch.as_tensor(slots[:max_slots], dtype=torch.long)
            slot_tensor[row_idx, gene_idx, : int(vals.numel())] = vals
            gene_mask[row_idx, gene_idx] = True
    return slot_tensor, gene_mask


def collate_perturb_v3_batch(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    gene_slot_tensor, gene_slot_mask = _pad_gene_slot_indices(
        [item["gene_slot_indices"] for item in batch], fixed_max_genes=2, fixed_max_slots=456
    )
    result: Dict[str, Any] = {
        "condition_name": [str(item["condition_name"]) for item in batch],
        "group_key": [str(item["group_key"]) for item in batch],
        "subgroup": [str(item.get("subgroup", "all")) for item in batch],
        "n_control_cells": torch.tensor([int(item["n_control_cells"]) for item in batch], dtype=torch.long),
        "n_perturb_cells": torch.tensor([int(item["n_perturb_cells"]) for item in batch], dtype=torch.long),
        "gene_slot_indices": [item["gene_slot_indices"] for item in batch],
        "gene_slot_tensor": gene_slot_tensor,
        "gene_slot_mask": gene_slot_mask,
        "control_mean_gene": torch.stack([item["control_mean_gene"] for item in batch]),
        "perturb_mean_gene": torch.stack([item["perturb_mean_gene"] for item in batch]),
        "target_delta_gene": torch.stack([item["target_delta_gene"] for item in batch]),
        "deg_mask_gene": torch.stack([item["deg_mask_gene"] for item in batch]),
        "top_deg_mask_gene": torch.stack([item["top_deg_mask_gene"] for item in batch]),
    }
    if "genept_cond" in batch[0]:
        result["genept_cond"] = torch.stack([item["genept_cond"] for item in batch])
    if "control_gene_cells" in batch[0]:
        result["control_gene_cells"] = [item["control_gene_cells"] for item in batch]
        result["perturbed_gene_cells"] = [item["perturbed_gene_cells"] for item in batch]
    return result


collate_batch = collate_perturb_v3_batch
PerturbConditionDataset = PerturbV3ConditionDataset


def build_dataset(
    paths, spec, split: str, *, benchmark_cells: int = 0, seed: int = 42,
    strategy: Optional[str] = None, genept_lookup: Optional[Mapping[str, Any]] = None,
    genept_dim: int = 1536,
):
    """Open one split ("train"|"val"|"test") of one registered screen."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train|val|test, got {split!r}")
    return PerturbConditionDataset(
        data_path=str(paths.data(spec.name)),
        indices_dir=str(paths.indices),
        dataset_name=spec.name,
        deg_stats_path=str(paths.deg_stats(spec.name)) if spec.deg_stats else None,
        split=split,
        split_strategy=strategy or spec.split_strategy,
        condition_mode="gene",
        perturb_type="KO",
        top_deg_source="target_delta",
        normalize="cpm_log1p",
        benchmark_cells_per_condition=benchmark_cells,
        max_cells_per_mean=2048,
        seed=seed,
        verbose=False,
        genept_lookup=genept_lookup,
        genept_dim=genept_dim,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_canvas = sub.add_parser("canvas", help="run all 3 canvas build stages (map -> masks -> indices)")
    p_canvas.add_argument("--sources", required=True, type=Path)
    p_canvas.add_argument("--out", required=True, type=Path)
    p_canvas.add_argument("--h5ad", default=None)

    p_map = sub.add_parser("canvas-map", help="generate pathway canvas mapping CSV")
    p_map.add_argument("--h5ad-path", default=None)
    p_map.add_argument("--gtf-path", required=True)
    p_map.add_argument("--img-w", type=int, default=CANVAS_W)
    p_map.add_argument("--img-h", type=int, default=CANVAS_H)
    p_map.add_argument("--patch-w", type=int, default=PATCH_W)
    p_map.add_argument("--patch-h", type=int, default=PATCH_H)
    p_map.add_argument("--cell-index", type=int, default=0)
    p_map.add_argument("--mapping-out", required=True)
    p_map.add_argument("--viz-out", default=None)
    p_map.add_argument("--pathways-path", required=True)
    p_map.add_argument("--relations-path", required=True)
    p_map.add_argument("--gmt-path", required=True)

    p_mask = sub.add_parser("masks", help="build Perceiver attention masks")
    p_mask.add_argument("--mapping", required=True)
    p_mask.add_argument("--pathways", required=True)
    p_mask.add_argument("--relations", required=True)
    p_mask.add_argument("--hcb-merge", required=True)
    p_mask.add_argument("--output", required=True)

    p_idx = sub.add_parser("indices", help="build patch-major 14x11 pixel/gene index tensors")
    p_idx.add_argument("--mapping", required=True)
    p_idx.add_argument("--output", required=True)

    p_pert = sub.add_parser("perturbation", help="convert h5ad -> CSR mmap and compute DEG stats")
    p_pert.add_argument("--h5ad", default=None)
    p_pert.add_argument("--mmap-dir", default=None)
    p_pert.add_argument("--output-dir", required=True)
    p_pert.add_argument("--dataset-name", required=True)
    p_pert.add_argument("--condition-col", required=True)
    p_pert.add_argument("--control-col", default=None)
    p_pert.add_argument("--control-value", default="control")
    p_pert.add_argument("--control-pattern", default=None)
    p_pert.add_argument("--group-col", default=None)
    p_pert.add_argument("--gene-name-col", default="index")
    p_pert.add_argument("--matrix-layer", default="X")
    p_pert.add_argument("--required-obs-cols", default=None)
    p_pert.add_argument("--drop-missing-obs", action="store_true")
    p_pert.add_argument("--v22-indices-dir", required=True)
    p_pert.add_argument("--no-filter-genes", action="store_true")
    p_pert.add_argument("--min-cells", type=int, default=5)
    p_pert.add_argument("--normalize-condition", default="none", choices=["none", "gene", "drug", "auto", "raw"])
    p_pert.add_argument("--normalized-condition-col", default="perturbation_normalized")
    p_pert.add_argument("--skip-deg", action="store_true")
    p_pert.add_argument("--skip-mmap", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "canvas":
        build_canvas(args.sources, args.out, h5ad=args.h5ad)
    elif args.command == "canvas-map":
        run_canvas_map(
            gtf_path=args.gtf_path, pathways_path=args.pathways_path, relations_path=args.relations_path,
            gmt_path=args.gmt_path, mapping_out=args.mapping_out, h5ad_path=args.h5ad_path,
            viz_out=args.viz_out, img_w=args.img_w, img_h=args.img_h,
            patch_w=args.patch_w, patch_h=args.patch_h, cell_index=args.cell_index,
        )
    elif args.command == "masks":
        build_masks(args.mapping, args.pathways, args.relations, args.hcb_merge, output_dir=args.output)
    elif args.command == "indices":
        save_indices(args.output, args.mapping)
    elif args.command == "perturbation":
        preprocess_perturbation(args)


if __name__ == "__main__":
    main()


__all__ = [
    "SparseMmapStore",
    "PerturbV3ConditionDataset",
    "PerturbConditionDataset",
    "collate_perturb_v3_batch",
    "collate_batch",
    "build_dataset",
    "parse_gene_condition",
    "load_genept_lookup",
    "build_canvas",
    "run_canvas_map",
    "build_masks",
    "build_gene_indices",
    "build_pixel_to_gene_agg_matrix",
    "save_indices",
    "h5ad_to_mmap",
    "compute_deg_stats",
    "preprocess_perturbation",
    "_normalize_patch_rows_rect",
    "PERTURB_TYPE_TO_ID",
]
